"""IonQ's real native gate set (gpi, gpi2, zz) via ``qiskit-ionq``, and IonQ's free cloud simulator.

* **Gate counts.** When ``qiskit-ionq`` is installed, circuits for IonQ devices are compiled onto its real native
  target, so native gate counts are the vendor's (``gpi``/``gpi2``/``zz``). Without it, a small built-in model of
  ``rz``/``sx``/``x``/``zz`` is used and every result says so. ``PQV_IONQ_NATIVE=model`` forces the model.
* **Simulation.** With ``IONQ_API_KEY``, ``qiskit-ionq`` and internet, noisy simulation can run on IonQ's free cloud
  simulator using the device's named noise model. Otherwise the local Aer model runs. Results always say which.

Nothing here ever targets real IonQ hardware: the only backend this module submits to is ``ionq_simulator``.
"""
from __future__ import annotations

import math

from qiskit import QuantumCircuit

from ._env import env
from .circuits import normalize_counts
from .native import NativeTarget, _split_large_zz
from .sources import SourceUnavailable

_OFFLINE_TOKEN = "offline-transpile-only"   # building a backend object never contacts IonQ
_native_cache: dict[str, object] = {}


class CloudSimUnavailable(SourceUnavailable):
    """IonQ's cloud simulator cannot be used (no key, no library, or the call failed)."""


def version() -> str | None:
    try:
        import qiskit_ionq
        return getattr(qiskit_ionq, "__version__", "unknown")
    except ImportError:
        return None


def available() -> bool:
    """True if the vendor native gate set can be used (qiskit-ionq installed and not disabled)."""
    if (env("PQV_IONQ_NATIVE") or "").lower() == "model":
        return False
    return version() is not None


def gateset_info() -> dict:
    if available():
        return {"gate_set": "qiskit-ionq native (gpi, gpi2, zz)", "vendor_native": True, "qiskit_ionq": version()}
    why = ("forced by PQV_IONQ_NATIVE=model" if version() is not None else
           'qiskit-ionq is not installed (pip install "py-quantum-verifier[live]")')
    return {"gate_set": "built-in model (rz, sx, x, zz)", "vendor_native": False,
            "note": f"{why}; native single-qubit counts are model units, the two-qubit count is the same"}


def backend_name(device_name: str) -> str:
    """Name qiskit-ionq understands for a library device name (presets map to forte-1)."""
    n = device_name.strip().lower()
    if n in ("ionq-forte-1", "ionq", "forte", "forte-1", "forte1"):
        return "qpu.forte-1"
    if n in ("simulator", "ionq_simulator"):
        return "qpu.forte-1"        # the bare simulator target defaults to the legacy MS gateset
    if n.startswith("forte-") or n.startswith("aria-"):
        return "qpu." + n
    return n


def native_backend(device_name: str, api_key: str | None = None):
    """qiskit-ionq backend carrying the native target (gateset='native'). No network without a real key."""
    name = backend_name(device_name)
    key = api_key or _OFFLINE_TOKEN
    ck = f"{name}:{bool(api_key)}"
    if ck not in _native_cache:
        import warnings

        from qiskit_ionq import IonQProvider
        with warnings.catch_warnings():     # vendor warns about Qiskit's *default* opt level, which we never use
            warnings.simplefilter("ignore")
            _native_cache[ck] = IonQProvider(key).get_backend(name, gateset="native")
    return _native_cache[ck]


def _opaque_rzz(circuit: QuantumCircuit) -> QuantumCircuit:
    """Replace each ``rzz`` by a gate named ``rzz_unpatched`` that only has the generic ``cx.rz.cx`` definition.

    That is what a compiler without the direct rzz->zz rule falls back to at the *translation* stage; keeping it
    opaque until then stops the earlier optimisation passes from merging neighbouring chunks, so the vendor's real
    transpiler produces the same inflated output as the unpatched toolchain. No global Qiskit state is touched.
    """
    from qiskit.circuit import Gate
    out = circuit.copy_empty_like()
    for inst in circuit.data:
        if inst.operation.name == "rzz":
            g = Gate("rzz_unpatched", 2, [inst.operation.params[0]])
            body = QuantumCircuit(2)
            body.cx(0, 1)
            body.rz(inst.operation.params[0], 1)
            body.cx(0, 1)
            g.definition = body
            out.append(g, inst.qubits)
        else:
            out.append(inst.operation, inst.qubits, inst.clbits)
    return out


def compile_native(circuit: QuantumCircuit, target: NativeTarget, device_name: str = "ionq-forte-1") -> QuantumCircuit:
    """Transpile onto IonQ's real native gate set.

    Large-angle ``rzz`` is split into valid chunks first (exact). With the correct rzz->zz rule each chunk becomes
    one native ``zz``; with ``direct_rzz=False`` the circuit is expanded to ``cx`` form first, which is what an
    unpatched compiler does and reproduces the silent blowup with the vendor's real transpiler.
    """
    from qiskit import transpile
    from qiskit.circuit.library import RZZGate
    from qiskit_ionq.ionq_gates import ZZGate as IonQZZ

    circ = _split_large_zz(circuit)
    if target.direct_rzz:
        out = circ.copy_empty_like()
        for inst in circ.data:
            if inst.operation.name == "rzz" and not inst.operation.is_parameterized():
                out.append(IonQZZ(float(inst.operation.params[0]) / (2 * math.pi)), inst.qubits)
            else:
                out.append(inst.operation, inst.qubits, inst.clbits)
        circ = out
    else:
        circ = _opaque_rzz(circ)
    return transpile(circ, backend=native_backend(device_name), optimization_level=1, seed_transpiler=0)


def to_aer(native: QuantumCircuit) -> QuantumCircuit:
    """Rewrite vendor gates Aer does not know into ones it does (gpi/gpi2 -> u, zz -> rzz). Exact up to phase."""
    from qiskit.quantum_info import Operator
    from qiskit.synthesis import OneQubitEulerDecomposer
    dec = OneQubitEulerDecomposer("U3")
    out = native.copy_empty_like()
    for inst in native.data:
        name = inst.operation.name
        if name == "zz":
            out.rzz(2 * math.pi * float(inst.operation.params[0]), *inst.qubits)
        elif name in ("gpi", "gpi2"):
            th, ph, lam = dec.angles(Operator(inst.operation).data)
            out.u(th, ph, lam, inst.qubits[0])
        else:
            out.append(inst.operation, inst.qubits, inst.clbits)
    return out


# ------------------------------------------------------------------ cloud simulator
def cloud_wanted(device) -> str | None:
    """None if the cloud simulator is usable for ``device``; otherwise the reason it is not."""
    if device.target.two_qubit_native != "zz":
        return "not an IonQ device"
    cal = device.calibration
    if cal is None or cal.provider != "ionq":
        return "named preset or non-IonQ device (cloud simulation applies to real IonQ device names)"
    if not env("IONQ_API_KEY"):
        return "IONQ_API_KEY is not set"
    if version() is None:
        return 'qiskit-ionq is not installed (pip install "py-quantum-verifier[live]")'
    if (env("PQV_IONQ_NATIVE") or "").lower() == "model":
        return "PQV_IONQ_NATIVE=model"
    return None


def run_cloud(native: QuantumCircuit, device, shots: int, *, timeout: float = 300.0, provider_cls=None) -> dict:
    """Run an already-native circuit on IonQ's free cloud simulator with the device's named noise model.

    Raises :class:`CloudSimUnavailable` on any failure. Never targets a QPU.
    """
    why = cloud_wanted(device)
    if why:
        raise CloudSimUnavailable(why)
    try:
        if provider_cls is None:
            from qiskit_ionq import IonQProvider as provider_cls
        import warnings
        provider = provider_cls(env("IONQ_API_KEY"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sim = provider.get_backend("ionq_simulator", gateset="native")
        model = backend_name(device.calibration.device).replace("qpu.", "")
        sim.set_options(noise_model=model)
        job = sim.run(native, shots=shots)
        counts = job.result(timeout=timeout).get_counts() if timeout else job.result().get_counts()
    except CloudSimUnavailable:
        raise
    except Exception as e:  # network, auth, vendor errors: all mean "cloud simulator unavailable"
        raise CloudSimUnavailable(f"IonQ cloud simulator call failed: {e}") from e
    return {"counts": normalize_counts(counts), "noise_model": model}
