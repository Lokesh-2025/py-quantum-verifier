"""Statistical and "mundane explanation" checks, ported from the reference verifier.

Informational unless noted: only ground_truth_check, required_shots_check and
gate synthesis can BLOCK a verdict (same as the reference tool).
"""
from __future__ import annotations

import math

from qiskit import QuantumCircuit

from .stats import binom_tail, norm_ppf, required_shots, wilson_interval


# ------------------------------------------------------------- ground truth
def ground_truth_check(hw_counts: dict, expected_marked_bitstrings: list, expected_amplification: float,
                       tolerance: float = 0.5, tolerance_breakdown: dict | None = None) -> dict:
    """Compare observed amplification (P(marked) / uniform baseline) with a known expectation."""
    if not hw_counts:
        return {"applicable": False, "note": "No counts available."}
    total = sum(hw_counts.values())
    marked = set(expected_marked_bitstrings)
    n_qubits = len(next(iter(hw_counts)))
    hits = sum(c for b, c in hw_counts.items() if b in marked)
    observed = (hits / total) / (len(marked) / 2 ** n_qubits) if total else 0
    lo, hi = expected_amplification * (1 - tolerance), expected_amplification * (1 + tolerance)
    within = lo <= observed <= hi
    res = {"applicable": True, "observed_amplification": round(observed, 3),
           "expected_amplification": expected_amplification, "accepted_range": [round(lo, 3), round(hi, 3)],
           "within_tolerance": within,
           "verdict": ("Claimed signal is consistent with hardware-predicted behavior." if within else
                       f"Claimed signal ({expected_amplification}x) is NOT distinguishable from hardware-predicted "
                       f"behavior ({round(observed, 2)}x) — the experiment cannot currently support this claim.")}
    if tolerance_breakdown is not None:
        res["tolerance_breakdown"] = tolerance_breakdown
    return res


def required_shots_check(n_marked: int, expected_amplification: float, n_qubits: int, requested_shots: int,
                         confidence: float = 0.95, power: float = 0.80) -> dict:
    """Could this claim ever be distinguished from noise at the requested shot count? Computed before running."""
    p0 = n_marked / 2 ** n_qubits
    p1 = min(expected_amplification * p0, 1.0)
    if p1 <= p0:
        return {"applicable": False,
                "note": f"expected_amplification={expected_amplification}x implies no real effect over the "
                        f"{round(p0, 6)} baseline — a power check does not apply to a claim of 'no improvement'."}
    need = required_shots(n_marked, n_qubits, expected_amplification, confidence, power)
    passed = requested_shots >= need
    return {"applicable": True, "null_hypothesis_probability": round(p0, 6), "claimed_probability": round(p1, 6),
            "required_shots": need, "requested_shots": requested_shots, "confidence": confidence, "power": power,
            "passed": passed,
            "verdict": (f"{requested_shots} shots is enough to distinguish this claim from noise ({need} required at "
                        f"{int(confidence * 100)}% confidence, {int(power * 100)}% power)." if passed else
                        f"{requested_shots} shots is NOT enough — this claim cannot be reliably distinguished from "
                        f"noise even if it is completely true. Needs at least {need} shots at "
                        f"{int(confidence * 100)}% confidence, {int(power * 100)}% power.")}


def ground_truth_significance_test(hw_counts: dict, expected_marked_bitstrings: list,
                                   expected_amplification: float, tolerance: float = 0.5,
                                   alpha: float = 0.05) -> dict:
    """TOST equivalence test via Wilson CI containment: VERIFIED / FAIL / INCONCLUSIVE (informational)."""
    if not hw_counts:
        return {"applicable": False, "note": "No counts available."}
    total = sum(hw_counts.values())
    if total == 0:
        return {"applicable": False, "note": "Zero total shots — nothing to test."}
    marked = set(expected_marked_bitstrings)
    n_qubits = len(next(iter(hw_counts)))
    k = sum(c for b, c in hw_counts.items() if b in marked)
    baseline = len(marked) / 2 ** n_qubits
    if baseline <= 0:
        return {"applicable": False, "note": "No marked bitstrings — nothing to test against."}
    p_claimed = min(1.0, baseline * expected_amplification)
    observed_amp = (k / total) / baseline
    p_lo, p_hi = max(0.0, p_claimed * (1 - tolerance)), min(1.0, p_claimed * (1 + tolerance))
    if p_hi <= p_lo:
        return {"applicable": False, "note": f"Degenerate equivalence band [{p_lo}, {p_hi}]."}
    upper_ok, lower_ok = p_hi < 1.0, p_lo > 0.0
    p_up = binom_tail(k, total, p_hi, "less") if upper_ok else None
    p_low = binom_tail(k, total, p_lo, "greater") if lower_ok else None
    tost_p = (max(p_up, p_low) if upper_ok and lower_ok else p_low if lower_ok else p_up if upper_ok else 0.0)
    ci_lo, ci_hi = wilson_interval(k, total, alpha)
    if ci_hi < p_lo or ci_lo > p_hi:
        verdict = "FAIL"
    elif ci_lo >= p_lo and ci_hi <= p_hi:
        verdict = "VERIFIED"
    else:
        verdict = "INCONCLUSIVE"
    res = {"applicable": True, "kind": "statistical", "marked_shots": k, "total_shots": total,
           "baseline_probability": round(baseline, 6), "claimed_probability": round(p_claimed, 6),
           "equivalence_margin": {"lower": round(p_lo, 6), "upper": round(p_hi, 6)},
           "observed_amplification": round(observed_amp, 4), "expected_amplification": expected_amplification,
           "confidence_interval": {"lower": round(ci_lo, 6), "upper": round(ci_hi, 6), "method": "wilson"},
           "p_value": round(tost_p, 6), "alpha": alpha, "tost_verdict": verdict,
           "equivalent_at_alpha": verdict == "VERIFIED", "one_sided": not (upper_ok and lower_ok)}
    if verdict == "INCONCLUSIVE":
        phat = k / total
        gap = (p_hi - p_lo) / 2 - abs(phat - (p_hi + p_lo) / 2)
        if gap > 0 and 0.0 < phat < 1.0:
            res["shots_needed_to_resolve"] = math.ceil((norm_ppf(1 - alpha) ** 2) * phat * (1 - phat) / gap ** 2)
    res["verdict"] = {
        "VERIFIED": f"VERIFIED: statistically equivalent to the claimed {expected_amplification}x within tolerance "
                    f"(TOST p={tost_p:.4g}).",
        "FAIL": f"FAIL: statistically confirmed NOT equivalent to the claimed {expected_amplification}x "
                f"(TOST p={tost_p:.4g}) — a real discrepancy, not just a lack of data.",
        "INCONCLUSIVE": f"INCONCLUSIVE: {total} shots is not enough to confirm or rule out equivalence (TOST p={tost_p:.4g})."
                        + (f" ~{res['shots_needed_to_resolve']} shots needed." if "shots_needed_to_resolve" in res else ""),
    }[verdict]
    return res


# ------------------------------------------------------------- multiple comparisons
def holm_bonferroni_adjust(p_values: list, family_size: int | None = None) -> list:
    """Holm-Bonferroni step-down adjustment; returns adjusted p-values in the input order."""
    m_sub = len(p_values)
    if m_sub == 0:
        return []
    m = family_size if family_size is not None else m_sub
    if m < m_sub:
        raise ValueError(f"family_size ({m}) is smaller than the number of p-values submitted ({m_sub}).")
    order = sorted(range(m_sub), key=lambda i: p_values[i])
    adj, running = [0.0] * m_sub, 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p_values[i])
        adj[i] = min(running, 1.0)
    return adj


def aggregate_significance(verify_results: list, alpha: float = 0.05, family_size: int | None = None) -> dict:
    """Holm-Bonferroni across a batch of verify results' significance tests (verdict dicts or Verdicts)."""
    def sig(r):
        checks = r.checks if hasattr(r, "checks") else r
        return checks.get("ground_truth_significance_test", {})

    for i, r in enumerate(verify_results):
        if sig(r).get("holm_adjusted"):
            raise ValueError(f"verify_results[{i}] already carries an adjusted p-value — pass the original, "
                             "unadjusted result (double correction is silently over-conservative).")
    raw = {i: sig(r)["p_value"] for i, r in enumerate(verify_results) if sig(r).get("applicable")}
    idx = list(raw)
    adj = dict(zip(idx, holm_bonferroni_adjust([raw[i] for i in idx], family_size)))
    n_family = family_size if family_size is not None else len(idx)
    per = []
    for i in range(len(verify_results)):
        if i in raw:
            per.append({"index": i, "applicable": True, "adjusted": True, "method": "holm", "m": n_family,
                        "raw_p_value": raw[i], "holm_adjusted_p_value": round(adj[i], 6),
                        "significant_before_correction": raw[i] < alpha, "significant_after_correction": adj[i] < alpha})
        else:
            per.append({"index": i, "applicable": False})
    before = sum(1 for p in raw.values() if p < alpha)
    after = sum(1 for a in adj.values() if a < alpha)
    return {"family_size": n_family, "submitted_count": len(idx), "alpha": alpha,
            "significant_before_correction": before, "significant_after_correction": after, "results": per,
            "verdict": ("No statistical tests in this batch were applicable — nothing to correct." if not idx else
                        f"Of {len(idx)} results tested (declared family size {n_family}), {before} looked significant "
                        f"on their own, but only {after} remain significant once corrected for the whole family.")}


# ------------------------------------------------------------- mundane explanations
def detect_reversed_bitstring_convention(expected_marked_bitstrings: list, hw_counts: dict) -> dict:
    """Is the claim built with Qiskit's bit order backwards (qubit 0 is the RIGHTMOST character)?"""
    if not hw_counts or not expected_marked_bitstrings:
        return {"applicable": False, "note": "No counts or no claimed bitstrings — nothing to check."}
    total = sum(hw_counts.values())
    if total == 0:
        return {"applicable": False, "note": "Zero total shots — nothing to check."}
    claimed = set(expected_marked_bitstrings)
    rev = {b[::-1] for b in expected_marked_bitstrings}
    if claimed == rev:
        return {"applicable": False, "note": "Claimed bitstring(s) are palindromic — nothing to distinguish."}
    c_rate = sum(c for b, c in hw_counts.items() if b in claimed) / total
    r_rate = sum(c for b, c in hw_counts.items() if b in rev) / total
    suspicious = r_rate > c_rate * 3 and r_rate > 0.5
    return {"applicable": True, "kind": "mundane_explanation", "claimed_match_rate": round(c_rate, 4),
            "reversed_match_rate": round(r_rate, 4), "suspected_reversed_bit_order": suspicious,
            "verdict": (f"SUSPICIOUS: the bit-reversed claim matches {round(r_rate * 100, 1)}% of shots vs "
                        f"{round(c_rate * 100, 1)}% as written — classic signature of Qiskit's bit ordering applied "
                        "backwards." if suspicious else
                        "No sign of reversed bit ordering.")}


def detect_suspicious_register_mapping(circuit: QuantumCircuit) -> dict:
    """Surface the real qubit->clbit measurement mapping so a non-identity one is checked, not assumed."""
    pairs = [(circuit.find_bit(i.qubits[0]).index, circuit.find_bit(i.clbits[0]).index)
             for i in circuit.data if i.operation.name == "measure"]
    if not pairs:
        return {"applicable": False, "note": "No measurement instructions found."}
    identity = all(q == c for q, c in pairs)
    dup = len({c for _, c in pairs}) < len(pairs)
    return {"applicable": True, "kind": "mundane_explanation", "measure_mapping": sorted(pairs),
            "is_identity_mapping": identity, "multiple_qubits_share_a_clbit": dup,
            "verdict": ("Multiple qubits are measured into the SAME classical bit — a later measurement silently "
                        "overwrites an earlier one." if dup else
                        f"Non-trivial qubit->clbit mapping: {sorted(pairs)}. Reading bitstring position i as "
                        "'qubit i' would be WRONG here." if not identity else
                        "Identity mapping — reading bitstring position i as qubit i is safe.")}


def detect_stale_job_result(hw_counts: dict, expected_total_shots: int, circuit_hash: str | None = None,
                            previously_seen_hashes: dict | None = None) -> dict:
    """Does a result's shot count match the request? (A mismatch suggests a stale or mismatched result.)"""
    if not hw_counts:
        return {"applicable": False, "note": "No counts to check."}
    actual = sum(hw_counts.values())
    ok = actual == expected_total_shots
    repeat = previously_seen_hashes.get(circuit_hash, 0) if circuit_hash and previously_seen_hashes is not None else None
    issues = []
    if not ok:
        issues.append(f"Counts sum to {actual} shots, but {expected_total_shots} were requested — this result may "
                      "not belong to this request (stale/cached response or mismatched job lookup).")
    if repeat is not None and repeat >= 3:
        issues.append(f"This exact circuit has been seen {repeat} times before — confirm it is a deliberate repeat.")
    return {"applicable": True, "kind": "mundane_explanation", "shot_count_matches": ok, "actual_total_shots": actual,
            "expected_total_shots": expected_total_shots, "repeat_count": repeat, "issues": issues,
            "verdict": " ".join(issues) if issues else "No sign of a stale or mismatched result."}


CHECK_TAXONOMY = {
    "semantic_check": {"kind": "structural", "rationale": "Hard pass/fail on circuit well-formedness."},
    "topology_check": {"kind": "structural", "rationale": "Heavy-hex degree limit — a fixed physical constraint."},
    "gate_synthesis_check": {"kind": "structural", "rationale": "Native-gate count inflation after translation (e.g. the rzz -> native ZZ bug)."},
    "classical_reduction_check": {"kind": "mundane_explanation", "rationale": "Is the circuit exactly classically resolvable (stabilizer path)? Informational."},
    "required_shots_check": {"kind": "structural", "rationale": "Power/feasibility check computed before data is collected."},
    "cross_check_fidelity_estimate": {"kind": "heuristic", "rationale": "Analytical vs simulated fidelity within a fixed tolerance."},
    "ground_truth_check": {"kind": "heuristic", "rationale": "Observed amplification within a tolerance band — a rule of thumb, not a hypothesis test."},
    "ground_truth_significance_test": {"kind": "statistical", "rationale": "TOST equivalence via Wilson CI containment (VERIFIED/FAIL/INCONCLUSIVE); the only check Holm-Bonferroni applies to."},
    "falsify.isolated_effect_size": {"kind": "heuristic", "rationale": "Control-arm effect size with a z-test (this library) — the reference reports a raw effect size only."},
    "detect_reversed_bitstring_convention": {"kind": "mundane_explanation", "rationale": "Bit-ordering mistake in the claim. Informational."},
    "detect_suspicious_register_mapping": {"kind": "mundane_explanation", "rationale": "Non-identity qubit->clbit mapping. Informational."},
    "detect_stale_job_result": {"kind": "mundane_explanation", "rationale": "Shot-count mismatch / repeat hash. Informational."},
}


def check_taxonomy() -> dict:
    """Which checks are structural, statistical, heuristic or mundane-explanation (Holm applies to statistical only)."""
    return CHECK_TAXONOMY
