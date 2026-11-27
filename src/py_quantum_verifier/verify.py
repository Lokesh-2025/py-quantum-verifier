"""verify_experiment: the full deterministic pre-flight pipeline."""
from __future__ import annotations

from .checks import gate_synthesis_check, semantic_check, topology_check
from .circuits import as_circuit
from .devices import Device, get_device
from .native import to_native
from .simulation import ideal_counts, noisy_counts_native
from .stats import required_shots, wilson_interval
from .verdict import Verdict


def ground_truth_check(counts: dict, marked: list[str], expected_amplification: float,
                       tolerance: float = 0.5, alpha: float = 0.05) -> dict:
    """Compare observed amplification of ``marked`` bitstrings with a known expectation.

    ``amplification`` = P(marked) / uniform baseline. Passes when the observed
    value is within ``expected * (1 ± tolerance)``. A Wilson interval is
    reported alongside so under-sampled results can be told apart from wrong ones.
    """
    total = sum(counts.values())
    n_bits = len(next(iter(counts)))
    baseline = len(set(marked)) / 2 ** n_bits
    hits = sum(c for b, c in counts.items() if b in set(marked))
    observed = (hits / total) / baseline if total and baseline else 0.0
    lo, hi = expected_amplification * (1 - tolerance), expected_amplification * (1 + tolerance)
    ci_lo, ci_hi = wilson_interval(hits, total, alpha)
    within = lo <= observed <= hi
    return {
        "observed_amplification": round(observed, 3),
        "expected_amplification": expected_amplification,
        "accepted_range": [round(lo, 3), round(hi, 3)],
        "amplification_ci": [round(ci_lo / baseline, 3), round(ci_hi / baseline, 3)],
        "within_tolerance": within,
        "message": ("Observed signal matches the claim under the device's noise model." if within else
                    f"Claimed {expected_amplification}x but the noise-aware simulation gives "
                    f"{observed:.2f}x — the experiment cannot support this claim."),
    }


def _block(checks, metrics, device, reason) -> Verdict:
    return Verdict("BLOCK", reason, device, checks, metrics)


def verify_experiment(
    circuit,
    device: "str | Device" = "ionq-forte-1",
    *,
    shots: int = 4096,
    expected_marked_bitstrings: list[str] | None = None,
    expected_amplification: float | None = None,
    tolerance: float = 0.5,
    seed: int | None = 1234,
) -> Verdict:
    """Run every pre-flight check and return a GO/BLOCK :class:`Verdict`.

    Pipeline: parse -> semantic -> topology -> shot-budget power check ->
    ideal simulation -> native-gateset translation + gate-synthesis inflation
    check -> noisy simulation under the device's noise model -> ground-truth
    check (only if ``expected_marked_bitstrings`` and ``expected_amplification``
    are given; otherwise use :func:`falsify_claim`).

    Fully offline: uses Qiskit Aer and the preset device models; no tokens.
    """
    dev = get_device(device)
    checks: dict = {}
    metrics: dict = {"shots": shots}

    try:
        qc = as_circuit(circuit)
    except Exception as e:  # parse failures are verdicts, not crashes
        return _block(checks, metrics, dev.name, f"Failed to parse circuit: {e}")
    metrics["n_qubits"] = qc.num_qubits

    checks["semantic"] = sem = semantic_check(qc)
    if not sem["passed"]:
        return _block(checks, metrics, dev.name, "Semantic check failed: " +
                      "; ".join(i["message"] for i in sem["issues"] if i["severity"] == "ERROR"))

    checks["topology"] = topo = topology_check(qc, dev)
    if not topo["passed"]:
        return _block(checks, metrics, dev.name, f"Topology check failed: {topo['note']}")

    claim = bool(expected_marked_bitstrings) and expected_amplification is not None
    if claim:
        need = required_shots(len(set(expected_marked_bitstrings)), qc.num_qubits, expected_amplification)
        checks["shot_budget"] = {"required_shots": need, "requested_shots": shots,
                                 "passed": need is None or shots >= need}
        if need is not None and shots < need:
            return _block(checks, metrics, dev.name,
                          f"{shots} shots cannot distinguish this claim from noise; need >= {need}.")

    checks["ideal_simulation"] = {"top_outcomes": dict(
        sorted(ideal_counts(qc, shots, seed).items(), key=lambda kv: -kv[1])[:5])}

    native = to_native(qc, dev.target)
    gsc = gate_synthesis_check(qc, dev, transpiled=native)
    checks["gate_synthesis"] = gsc
    metrics.update(logical_gate_count=gsc["logical_gate_count"], native_gate_count=gsc["native_gate_count"],
                   two_qubit_inflation_ratio=gsc["two_qubit_inflation_ratio"])
    if not gsc["passed"]:
        return _block(checks, metrics, dev.name, "Gate-synthesis check failed: " +
                      " ".join(v["message"] for v in gsc["violations"]))

    counts = noisy_counts_native(native, dev, shots, seed)
    checks["noisy_simulation"] = {"top_outcomes": dict(sorted(counts.items(), key=lambda kv: -kv[1])[:5]),
                                  "noise": dev.noise.__dict__}

    if claim:
        gt = ground_truth_check(counts, expected_marked_bitstrings, expected_amplification, tolerance)
        checks["ground_truth"] = gt
        metrics["observed_amplification"] = gt["observed_amplification"]
        if not gt["within_tolerance"]:
            return _block(checks, metrics, dev.name, gt["message"])
    else:
        checks["ground_truth"] = {"applicable": False,
                                  "note": "No claim supplied (discovery mode) — use falsify_claim()."}

    return Verdict("GO", "All checks passed.", dev.name, checks, metrics)
