"""Local ideal and noisy simulation via Qiskit Aer (no network, no tokens)."""
from __future__ import annotations

from qiskit import QuantumCircuit

from .circuits import normalize_counts
from .devices import Device
from .native import compile_for_device, to_simulable


def _aer():
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error, thermal_relaxation_error
    return AerSimulator, NoiseModel, ReadoutError, depolarizing_error, thermal_relaxation_error


def ideal_counts(circuit: QuantumCircuit, shots: int = 4096, seed: int | None = None) -> dict:
    AerSimulator, *_ = _aer()
    res = AerSimulator().run(circuit, shots=shots, seed_simulator=seed).result()
    return normalize_counts(res.get_counts())


def _gate_error(err, n_qubits, length_ns, t1_us, t2_us):
    """Depolarizing + thermal relaxation, the way Aer's NoiseModel.from_backend builds it."""
    from qiskit.quantum_info import average_gate_fidelity
    _, _, _, depolarizing_error, thermal_relaxation_error = _aer()
    d = 2 ** n_qubits
    relax = None
    relax_infid = 0.0
    if length_ns and t1_us and t2_us:
        t1, t2 = t1_us * 1e3, min(t2_us * 1e3, 2 * t1_us * 1e3)  # ns
        relax = thermal_relaxation_error(t1, t2, length_ns)
        if n_qubits == 2:
            relax = relax.expand(relax)
        relax_infid = 1 - average_gate_fidelity(relax)
    param = max(0.0, min(d / (d - 1) * max(0.0, err - relax_infid), 1.0))
    out = depolarizing_error(param, n_qubits) if param > 0 else None
    if relax is not None:
        out = relax if out is None else out.compose(relax)
    return out


def build_noise_model(device: Device):
    """Noise model for a device: per-qubit/pair detail from calibration, else averaged rates."""
    AerSimulator, NoiseModel, ReadoutError, depolarizing_error, _ = _aer()
    cal = device.calibration
    nm = NoiseModel()
    if cal is not None and cal.pair_error and cal.provider == "ibm":
        cached = getattr(cal, "_noise_model", None)
        if cached is not None:
            return cached
        for (q, gate), err in cal.gate1q_error.items():
            e = _gate_error(err, 1, cal.gate1q_length_ns.get((q, gate)), cal.t1_us.get(q), cal.t2_us.get(q))
            if e is not None:
                nm.add_quantum_error(e, [gate], [q])
        for (a, b), err in cal.pair_error.items():
            e = _gate_error(err, 2, cal.pair_length_ns.get((a, b)), None, None)
            if e is not None:
                nm.add_quantum_error(e, ["cz"], [a, b])
        for q in set(cal.readout_error) | set(cal.prob_meas0_prep1) | set(cal.prob_meas1_prep0):
            sym = cal.readout_error.get(q, 0.0)
            p01 = cal.prob_meas1_prep0.get(q, sym)   # prepared 0, read 1
            p10 = cal.prob_meas0_prep1.get(q, sym)   # prepared 1, read 0
            nm.add_readout_error(ReadoutError([[1 - p01, p01], [p10, 1 - p10]]), [q])
        cal._noise_model = nm
        return nm
    n = device.noise
    if n.p1 > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(n.p1, 1), ["sx", "x", "u"])
    if n.p2 > 0:
        two_q = ["rzz"] if device.target.two_qubit_native == "zz" else [device.target.two_qubit_native]
        nm.add_all_qubit_quantum_error(depolarizing_error(n.p2, 2), two_q)
    if n.readout > 0:
        r = n.readout
        nm.add_all_qubit_readout_error(ReadoutError([[1 - r, r], [r, 1 - r]]))
    return nm


def noisy_counts_native(native: QuantumCircuit, device: Device, shots: int = 4096,
                        seed: int | None = None) -> dict:
    """Run an already-native circuit under the device's noise model."""
    AerSimulator, *_ = _aer()
    sim_circuit = to_simulable(native)
    zz = device.target.two_qubit_native == "zz"
    basis = sorted((set(device.target.basis_gates) - {"zz"}) | ({"rzz", "u"} if zz else set()))
    sim = AerSimulator(noise_model=build_noise_model(device),
                       basis_gates=basis + ["measure", "barrier", "delay"])
    res = sim.run(sim_circuit, shots=shots, seed_simulator=seed).result()
    return normalize_counts(res.get_counts())


def noisy_counts(circuit: QuantumCircuit, device: Device, shots: int = 4096,
                 seed: int | None = None, *, cloud: str = "never") -> dict:
    """Compile and simulate; local Aer unless ``cloud`` is ``"auto"``/``"require"`` (see :func:`simulate_native`)."""
    return simulate_native(compile_for_device(circuit, device), device, shots, seed, cloud=cloud)[0]


def cloud_mode(source: str) -> str:
    """Map a data ``source`` onto how strictly IonQ's cloud simulator is wanted."""
    return {"live": "require", "auto": "auto"}.get(source, "never")


def simulate_native(native: QuantumCircuit, device: Device, shots: int = 4096, seed: int | None = None, *,
                    cloud: str = "auto") -> tuple[dict, dict]:
    """Noisy simulation of an already-native circuit; returns ``(counts, info)``.

    ``info["simulator"]`` is ``"ionq-cloud-simulator"`` or ``"local-aer"`` (always reported). For IonQ devices with
    ``IONQ_API_KEY`` + ``qiskit-ionq`` + internet the free cloud simulator is used (``cloud="auto"``/``"require"``);
    otherwise the local Aer model. ``cloud="require"`` raises :class:`SourceUnavailable` instead of falling back;
    ``cloud="never"`` always uses local Aer.
    """
    from . import ionq_native
    is_ionq = device.target.two_qubit_native == "zz"
    info: dict = {"simulator": "local-aer"}
    if is_ionq:
        info.update(ionq_native.gateset_info())
        if cloud != "never":
            why = ionq_native.cloud_wanted(device)
            if why is None:
                try:
                    out = ionq_native.run_cloud(native, device, shots)
                    info.update(simulator="ionq-cloud-simulator", noise_model_used=out["noise_model"],
                                simulator_note=f"IonQ cloud simulator with its named '{out['noise_model']}' noise model "
                                               "(calibration numbers are not used for the noise)")
                    return out["counts"], info
                except ionq_native.CloudSimUnavailable as e:
                    why = str(e)
            if cloud == "require":
                raise ionq_native.CloudSimUnavailable(f"IonQ cloud simulator required but unavailable: {why}")
            info["simulator_note"] = f"local Aer noise model used; IonQ cloud simulator unavailable: {why}"
        else:
            info["simulator_note"] = "local Aer noise model used (cloud simulator not requested)"
    counts = noisy_counts_native(native, device, shots, seed)
    return counts, info


def simulator_used(device: Device, cloud: str) -> str:
    """Which simulator a ``cloud`` setting will pick for ``device`` (reported on results; never contacts IonQ)."""
    from . import ionq_native
    if device.target.two_qubit_native == "zz" and cloud != "never" and ionq_native.cloud_wanted(device) is None:
        return "ionq-cloud-simulator"
    return "local-aer"
