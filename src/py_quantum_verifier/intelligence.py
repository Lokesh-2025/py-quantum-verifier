"""recommend_tolerance and the decomposed statistical + systematic tolerance estimator."""
from __future__ import annotations

import math

from . import memory
from .stats import wilson_interval

MIN_DATA_POINTS_FOR_RECOMMENDATION = 3
CREDIBILITY_K = MIN_DATA_POINTS_FOR_RECOMMENDATION * 2


def recommend_tolerance(provider: str, target_device: str, default: float = 0.5) -> dict:
    """Recommend an amplification tolerance from this tool's own recorded prediction accuracy.

    Needs the local memory (``memory.enable(path)``) to hold real prediction-vs-reality pairs;
    with fewer than 3 for this provider/device it returns ``default`` and says so.
    """
    summary = memory.memory_summary(provider)
    key = f"{provider}/{target_device}"
    data = summary.get("by_provider_device", {}).get(key)
    if not data or data["n"] < MIN_DATA_POINTS_FOR_RECOMMENDATION:
        return {"recommended_tolerance": default, "confidence": "default — not enough real data yet",
                "n_real_data_points": data["n"] if data else 0,
                "memory_enabled": memory.is_enabled(),
                "note": f"Fewer than {MIN_DATA_POINTS_FOR_RECOMMENDATION} real prediction-vs-reality pairs "
                        f"recorded for {key}"
                        + ("" if memory.is_enabled() else " (memory is disabled)")
                        + ". Using the standard default; recommending anything more specific would overclaim."}
    err = data["mean_relative_error"]
    rec = round(min(1.0, err * 1.5 + 0.1), 3)
    return {"recommended_tolerance": rec, "confidence": f"based on {data['n']} real prediction-vs-reality data point(s)",
            "n_real_data_points": data["n"], "observed_mean_relative_error": err, "memory_enabled": True,
            "note": f"Real predictions for {key} have been off by ~{err * 100:.1f}% on average. Recommending a "
                    "tolerance with margin above that observed error; small samples deserve real caution."}


def resolve_tolerance(provider: str, target_device: str, tolerance: float | None) -> tuple[float, str]:
    """Explicit values always win; None -> data-driven recommendation or the 0.5 default."""
    if tolerance is not None:
        return tolerance, "explicit"
    rec = recommend_tolerance(provider, target_device)
    if rec["confidence"].startswith("default"):
        return rec["recommended_tolerance"], "default (not enough data)"
    return rec["recommended_tolerance"], f"recommended ({rec['n_real_data_points']} data points)"


def _calibration_drift_proxy(device: str, n_two_qubit_gates) -> float | None:
    """Systematic-uncertainty estimate from how much the device's own avg two-qubit error moved over a week."""
    if not n_two_qubit_gates:
        return None
    from .history import device_history
    try:
        snaps = device_history(device, days=7).get("snapshots", [])
    except Exception:
        return None
    errs = [s["avg_cx_error"] for s in snaps if s.get("avg_cx_error") is not None]
    if len(errs) < 2:
        return None
    mean = sum(errs) / len(errs)
    std = math.sqrt(sum((e - mean) ** 2 for e in errs) / (len(errs) - 1))
    return round(abs((1 - mean) ** n_two_qubit_gates - (1 - min(1.0, mean + std)) ** n_two_qubit_gates), 4)


def estimate_tolerance_band(provider: str, target_device: str, hw_result: dict, marked_bitstrings: list,
                            default: float = 0.5, alpha: float = 0.05, *, use_history: bool = False) -> dict:
    """Decomposed tolerance: sampling noise (Wilson CI) combined in quadrature with a systematic term.

    The systematic term is the blend of recorded historical accuracy (Buhlmann-style credibility,
    smooth in sample size); with no history it is a calibration-drift proxy from the snapshot
    database (only if ``use_history=True``, since that needs internet), else ``default``.
    Informational ("shadow mode"): it never changes a verdict.
    """
    counts = (hw_result or {}).get("counts")
    if not counts:
        return {"applicable": False, "note": "No counts available to estimate a tolerance band from."}
    total = sum(counts.values())
    marked = set(marked_bitstrings or [])
    n_qubits = len(next(iter(counts)))
    marked_shots = sum(c for b, c in counts.items() if b in marked)
    baseline = len(marked) / 2 ** n_qubits if n_qubits else 0
    if total == 0 or baseline <= 0:
        return {"applicable": False, "note": "Zero shots or no marked bitstrings — nothing to estimate."}
    lo, hi = wilson_interval(marked_shots, total, alpha)
    obs = marked_shots / total / baseline
    statistical = ((hi - lo) / baseline / (2 * obs)) if obs > 0 else min(1.0, hi / baseline)

    data = memory.memory_summary(provider).get("by_provider_device", {}).get(f"{provider}/{target_device}")
    n_real = data["n"] if data else 0
    if data and data.get("mean_relative_error") is not None:
        z = n_real / (n_real + CREDIBILITY_K)
        systematic = z * min(1.0, data["mean_relative_error"] * 1.5 + 0.1) + (1 - z) * default
        source = f"historical (blended, n={n_real}, credibility={round(z, 2)})"
    else:
        proxy = _calibration_drift_proxy(target_device, hw_result.get("n_two_qubit_gates")) if use_history else None
        if proxy is not None:
            systematic, source = proxy, "calibration_drift_proxy"
        else:
            systematic, source = default, "default (no history, no calibration data)"
    combined = min(1.0, math.sqrt(statistical ** 2 + systematic ** 2))
    return {"applicable": True, "tolerance": round(combined, 4), "statistical": round(statistical, 4),
            "systematic": round(systematic, 4), "systematic_source": source, "n_real_data_points": n_real,
            "note": "Statistical half is sampling noise in this run's simulated shots; systematic half is recorded "
                    "historical accuracy or a calibration-drift proxy, never a silent guess. Informational only."}
