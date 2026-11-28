"""falsify_claim: control-circuit test that separates real entanglement from noise."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from qiskit import QuantumCircuit

from .circuits import as_circuit
from .devices import Device, resolve_device
from .simulation import cloud_mode, noisy_counts, simulator_used
from .stats import tvd, two_proportion_pvalue

ENTANGLING_GATES = {"cx", "cz", "cy", "ch", "cp", "crx", "cry", "crz", "cu", "cu1", "cu3",
                    "ecr", "rzz", "rxx", "ryy", "rzx", "zz", "ms", "swap", "iswap", "cnot", "ccx", "cswap"}


def build_control_circuit(circuit: QuantumCircuit) -> QuantumCircuit:
    """Same circuit with every multi-qubit gate removed (1q gates + measurements kept)."""
    control = QuantumCircuit(*circuit.qregs, *circuit.cregs)
    for inst in circuit.data:
        if inst.operation.name.lower() in ENTANGLING_GATES:
            continue
        control.append(inst.operation, inst.qubits, inst.clbits)
    return control


@dataclass
class FalsificationReport:
    supported: bool
    verdict: str                      # "SUPPORTED" | "NOT_SUPPORTED"
    device: str
    entangling_gates_removed: int
    real_signal: float | None = None
    control_signal: float | None = None
    isolated_effect: float | None = None
    p_value: float | None = None
    tvd: float | None = None
    tvd_noise_floor: float | None = None
    most_boosted: list = field(default_factory=list)
    interpretation: str = ""
    calibration: str = ""
    simulator: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def falsify_claim(
    circuit,
    device: "str | Device" = "ionq-forte-1",
    marked_bitstrings: list[str] | None = None,
    *,
    shots: int = 4096,
    alpha: float = 0.01,
    min_effect: float = 0.05,
    seed: int | None = 1234,
    source: str = "auto",
    max_age_hours: float = 6.0,
) -> FalsificationReport:
    """Test whether a circuit's claimed effect actually comes from its entangling gates.

    Builds a control (entangling gates removed, everything else identical) and
    runs both through the same noisy simulation. Readout bias and SPAM hit both
    arms equally, so the *difference* is the effect the entanglement itself
    contributes. A pretty-looking signal that the control reproduces is noise
    or a product-state artifact, not entanglement.

    With ``marked_bitstrings``: effect = P(marked | real) - P(marked | control),
    tested with a one-sided two-proportion z-test. Without (discovery mode):
    total-variation distance real-vs-control, compared with the sampling-noise
    floor measured from two independent control runs.
    """
    qc = as_circuit(circuit)
    dev = resolve_device(device, source, max_age_hours=max_age_hours)
    removed = sum(1 for i in qc.data if i.operation.name.lower() in ENTANGLING_GATES)
    if removed == 0:
        raise ValueError("Circuit has no entangling gates — there is no entanglement claim to falsify.")
    control = build_control_circuit(qc)
    base = 0 if seed is None else seed
    cm = cloud_mode(source)
    real = noisy_counts(qc, dev, shots, None if seed is None else base, cloud=cm)
    ctrl = noisy_counts(control, dev, shots, None if seed is None else base + 1, cloud=cm)

    rep = FalsificationReport(False, "NOT_SUPPORTED", dev.name, removed, calibration=dev.provenance,
                            simulator=simulator_used(dev, cm))
    rt, ct = sum(real.values()), sum(ctrl.values())
    if marked_bitstrings:
        marked = set(marked_bitstrings)
        rk = sum(c for b, c in real.items() if b in marked)
        ck = sum(c for b, c in ctrl.items() if b in marked)
        rep.real_signal, rep.control_signal = round(rk / rt, 4), round(ck / ct, 4)
        rep.isolated_effect = round(rk / rt - ck / ct, 4)
        rep.p_value = two_proportion_pvalue(rk, rt, ck, ct)
        rep.supported = rep.isolated_effect >= min_effect and rep.p_value < alpha
        rep.interpretation = (
            f"Marked outcomes: {rep.real_signal:.3f} real vs {rep.control_signal:.3f} control "
            f"(entangling gates removed); isolated effect {rep.isolated_effect:+.3f}, p={rep.p_value:.2g}. "
            + ("The entangling gates produce this signal." if rep.supported else
               "The control reproduces the signal — it comes from noise/readout bias or product-state "
               "structure, not entanglement."))
    else:
        ctrl2 = noisy_counts(control, dev, shots, None if seed is None else base + 2, cloud=cm)
        rep.tvd = round(tvd(real, ctrl), 4)
        rep.tvd_noise_floor = round(tvd(ctrl, ctrl2), 4)
        rep.supported = rep.tvd > max(min_effect, 3 * rep.tvd_noise_floor)
        rep.most_boosted = sorted(set(real) | set(ctrl), reverse=True,
                                  key=lambda k: real.get(k, 0) / rt - ctrl.get(k, 0) / ct)[:5]
        rep.interpretation = (
            f"Real vs control TVD {rep.tvd:.3f} (sampling floor {rep.tvd_noise_floor:.3f}). "
            + ("Entanglement measurably changes the output." if rep.supported else
               "Output is indistinguishable from the entanglement-free control."))
    rep.verdict = "SUPPORTED" if rep.supported else "NOT_SUPPORTED"
    return rep
