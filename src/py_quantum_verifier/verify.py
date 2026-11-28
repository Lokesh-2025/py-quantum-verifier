"""verify_experiment: the full deterministic pre-flight pipeline (parity port of the reference verifier)."""
from __future__ import annotations

from qiskit import qasm2

from . import memory
from .checks import gate_synthesis_check, semantic_check, topology_check
from .checks_extra import (
    detect_reversed_bitstring_convention, detect_stale_job_result, detect_suspicious_register_mapping,
    ground_truth_check, ground_truth_significance_test, required_shots_check,
)
from .circuits import as_circuit
from .devices import Device, resolve_device
from .intelligence import estimate_tolerance_band, resolve_tolerance
from .native import compile_for_device
from .sources import SourceUnavailable
from .simulation import cloud_mode, ideal_counts, simulate_native
from .stabilizer import classical_reduction_check
from .verdict import Verdict

__all__ = ["verify_experiment", "ground_truth_check", "cross_check_fidelity_estimate", "hardware_aware_simulation"]


def provider_of(dev: Device) -> str:
    return "ibm" if dev.target.two_qubit_native == "cz" else "ionq"


def hardware_aware_simulation(circuit, dev: Device, shots: int = 4096, seed: int | None = 1234, *,
                              cloud: str = "auto") -> dict:
    """Compile onto the device (real coupling map when known) and simulate under its noise model.

    IonQ devices use IonQ's free cloud simulator when a key, ``qiskit-ionq`` and internet are available (see
    :func:`~py_quantum_verifier.simulation.simulate_native`); the result says which simulator ran. ``cloud="require"``
    raises :class:`SourceUnavailable` instead of falling back to the local model.
    """
    try:
        native = compile_for_device(circuit, dev)
        counts, sim_info = simulate_native(native, dev, shots, seed, cloud=cloud)
    except SourceUnavailable:
        raise
    except Exception as e:
        return {"error": f"hardware-aware simulation failed on {dev.name}: {e}"}
    gsc = gate_synthesis_check(circuit, dev, transpiled=native)
    ops = native.count_ops()
    out = {"counts": counts, "total_shots": sum(counts.values()), "transpiled_gate_count": native.size(),
           "gate_synthesis_check": gsc, "calibration": dev.calibration.summary() if dev.calibration else None,
           "simulation_type": (f"full noisy simulation on {sim_info['simulator']}, {dev.provenance}"),
           "simulator": sim_info["simulator"], "simulator_info": sim_info,
           "_native": native}
    if provider_of(dev) == "ibm":
        n_2q = sum(ops.get(k, 0) for k in ("cx", "ecr", "cz"))
        errs = list((dev.calibration.pair_error if dev.calibration else {}).values())
        avg = sum(errs) / len(errs) if errs else dev.noise.p2
        out.update(n_two_qubit_gates=n_2q, estimated_fidelity=round((1 - avg) ** n_2q, 4) if n_2q else 1.0)
    return out


def cross_check_fidelity_estimate(circuit, hw_result: dict, shots: int = 4096, seed: int | None = 1234) -> dict:
    """Second opinion on the analytical fidelity estimate: distribution overlap of ideal vs noisy counts."""
    if hw_result.get("counts") is None or hw_result.get("estimated_fidelity") is None:
        return {"applicable": False, "note": "Needs both a noisy simulation and an analytical estimate."}
    ideal = ideal_counts(circuit, shots, seed)
    it, nt = sum(ideal.values()), sum(hw_result["counts"].values())
    ip = {b: c / it for b, c in ideal.items()}
    npb = {b: c / nt for b, c in hw_result["counts"].items()}
    overlap = sum(min(ip.get(b, 0.0), npb.get(b, 0.0)) for b in set(ip) | set(npb))
    analytical = hw_result["estimated_fidelity"]
    gap = abs(overlap - analytical)
    sig = gap > 0.25
    return {"applicable": True, "analytical_estimate": analytical, "simulated_overlap_fidelity": round(overlap, 4),
            "disagreement": round(gap, 4), "significant_disagreement": sig,
            "verdict": (f"Analytical estimate ({analytical}) and simulated overlap ({round(overlap, 4)}) disagree by "
                        f"{round(gap, 4)} — investigate before trusting either." if sig else
                        f"Analytical estimate ({analytical}) and simulated overlap ({round(overlap, 4)}) are consistent.")}


def _block(checks, metrics, dev: Device, reason: str) -> Verdict:
    return Verdict("BLOCK", reason, dev.name, checks, metrics, dev.calibration.summary() if dev.calibration else
                   {"label": dev.provenance, "source": "builtin"})


def verify_experiment(
    circuit,
    device: "str | Device" = "ionq-forte-1",
    *,
    shots: int = 4096,
    expected_marked_bitstrings: list[str] | None = None,
    expected_amplification: float | None = None,
    tolerance: float | None = None,
    seed: int | None = 1234,
    source: str = "auto",
    max_age_hours: float = 6.0,
) -> Verdict:
    """Run every pre-flight check and return a GO/BLOCK :class:`Verdict`.

    Pipeline: parse -> semantic -> topology -> classical reduction (info) -> register mapping (info) ->
    shot-budget power check -> ideal simulation -> compile onto the device (real coupling map when real IBM
    calibration is available) + gate-synthesis inflation check -> noisy simulation -> stale-result check ->
    fidelity cross-check (IBM) -> ground truth (+ significance test, bit-order check) when a claim is given.

    ``source``: ``"auto"`` (live > snapshot > built-in), ``"live"``, ``"snapshot"`` or ``"builtin"``; the data
    used is reported on the verdict. An explicit live/snapshot raises if unavailable. Named presets
    (``"ibm-heron"``, ``"ionq-forte-1"``) are always built-in in auto mode.
    ``tolerance=None`` resolves to a data-driven recommendation from local memory (if enabled) or 0.5.
    """
    dev = resolve_device(device, source, max_age_hours=max_age_hours)
    provider = provider_of(dev)
    tolerance, tol_source = resolve_tolerance(provider, dev.name, tolerance)
    checks: dict = {}
    metrics: dict = {"shots": shots, "tolerance_used": tolerance, "tolerance_source": tol_source,
                     "data_source": dev.calibration.source if dev.calibration else "builtin",
                     "calibration": dev.provenance}

    try:
        qc = as_circuit(circuit)
    except Exception as e:
        return _block(checks, metrics, dev, f"Failed to parse circuit: {e}")
    metrics["n_qubits"] = qc.num_qubits

    checks["semantic"] = sem = semantic_check(qc)
    if not sem["passed"]:
        return _block(checks, metrics, dev, "Semantic check failed: " +
                      "; ".join(i["message"] for i in sem["issues"] if i["severity"] == "ERROR"))

    checks["topology"] = topo = topology_check(qc, dev)
    if not topo["passed"]:
        return _block(checks, metrics, dev, f"Topology check failed: {topo['note']}")

    checks["classical_reduction"] = classical_reduction_check(qc)
    checks["register_mapping"] = detect_suspicious_register_mapping(qc)

    claim = bool(expected_marked_bitstrings) and expected_amplification is not None
    if claim:
        pc = required_shots_check(len(set(expected_marked_bitstrings)), expected_amplification, qc.num_qubits, shots)
        checks["shot_budget"] = pc
        if pc["applicable"] and not pc["passed"]:
            return _block(checks, metrics, dev, pc["verdict"])

    try:
        ideal = ideal_counts(qc, shots, seed)
    except Exception as e:
        return _block(checks, metrics, dev, f"Ideal simulation failed: {e}")
    checks["ideal_simulation"] = {"top_outcomes": dict(sorted(ideal.items(), key=lambda kv: -kv[1])[:5])}

    hw = hardware_aware_simulation(qc, dev, shots, seed, cloud=cloud_mode(source))
    if "error" in hw:
        checks["noisy_simulation"] = {"error": hw["error"]}
        return _block(checks, metrics, dev, hw["error"])
    native = hw.pop("_native")
    gsc = hw["gate_synthesis_check"]
    checks["noisy_simulation"] = {"top_outcomes": dict(sorted(hw["counts"].items(), key=lambda kv: -kv[1])[:5]),
                                  "simulation_type": hw["simulation_type"], "noise": dev.noise.__dict__,
                                  **{k: v for k, v in hw["simulator_info"].items() if k != "qiskit_ionq"}}
    metrics["simulator"] = hw["simulator"]
    if "gate_set" in hw["simulator_info"]:
        metrics["gate_set"] = hw["simulator_info"]["gate_set"]
    checks["stale_result"] = detect_stale_job_result(hw["counts"], shots)
    checks["gate_synthesis"] = gsc
    metrics.update(logical_gate_count=gsc["logical_gate_count"], native_gate_count=gsc["native_gate_count"],
                   two_qubit_inflation_ratio=gsc["two_qubit_inflation_ratio"],
                   native_two_qubit_gates=gsc["native_two_qubit_gates"])
    if not gsc["passed"]:
        return _block(checks, metrics, dev, "Gate-synthesis check failed: " +
                      " ".join(v["message"] for v in gsc["violations"]))

    if provider == "ibm":
        checks["fidelity_cross_check"] = cross_check_fidelity_estimate(qc, hw, shots, seed)
        metrics["estimated_fidelity"] = hw.get("estimated_fidelity")

    if claim:
        band = estimate_tolerance_band(
            provider, dev.name, hw, expected_marked_bitstrings, default=tolerance,
            use_history=bool(dev.calibration and dev.calibration.source != "builtin"))
        gt = ground_truth_check(hw["counts"], expected_marked_bitstrings, expected_amplification, tolerance, band)
        checks["ground_truth"] = gt
        sig = ground_truth_significance_test(hw["counts"], expected_marked_bitstrings, expected_amplification, tolerance)
        checks["ground_truth_significance_test"] = sig
        checks["reversed_bitstring"] = detect_reversed_bitstring_convention(expected_marked_bitstrings, hw["counts"])
        metrics["observed_amplification"] = gt.get("observed_amplification")
        if memory.is_enabled():
            try:
                q = qasm2.dumps(qc)
            except Exception:
                q = repr(qc)
            memory.record_shadow_mode_comparison(provider, dev.name, q, gt, sig, tolerance)
            memory.record_tolerance_v2_comparison(provider, dev.name, q, gt, tolerance, tol_source, band)
        if gt.get("applicable") and not gt["within_tolerance"]:
            return _block(checks, metrics, dev, gt["verdict"])
    else:
        checks["ground_truth"] = {"applicable": False,
                                  "note": "No claim supplied (discovery mode) — use falsify_claim()."}

    cal = dev.calibration.summary() if dev.calibration else {"label": dev.provenance, "source": "builtin"}
    return Verdict("GO", "All checks passed.", dev.name, checks, metrics, cal)
