"""find_robust_circuit: rank candidates by noisy performance, not ideal performance."""
from __future__ import annotations

import numpy as np

from .circuits import as_circuit
from .devices import Device, resolve_device
from .native import compile_for_device
from .simulation import cloud_mode, simulate_native, simulator_used


def _amplification(native, dev, marked, shots, seed, cloud="never") -> float:
    counts, _ = simulate_native(native, dev, shots, seed, cloud=cloud)
    total = sum(counts.values())
    n_bits = len(next(iter(counts)))
    hits = sum(c for b, c in counts.items() if b in marked)
    return (hits / total) / (len(marked) / 2 ** n_bits)


def find_robust_circuit(
    candidates: list,
    device: "str | Device" = "ionq-forte-1",
    marked_bitstrings: list[str] | None = None,
    *,
    shots: int = 2048,
    n_scoring_runs: int = 3,
    variance_penalty: float = 1.0,
    seed: int = 1234,
    source: str = "auto",
    max_age_hours: float = 6.0,
) -> dict:
    """Pick the candidate that holds up under the device's noise.

    Each candidate is translated to the native gateset, scored over
    ``n_scoring_runs`` independent noisy runs as ``mean - variance_penalty*std``
    of amplification on ``marked_bitstrings``, and the winner is re-run once on
    a fresh seed it was never scored on (train/test split). A circuit that
    wins on ideal simulation but is fragile under noise loses here.
    """
    if len(candidates) < 2:
        raise ValueError("Need at least 2 candidates to compare.")
    if not marked_bitstrings:
        raise ValueError("marked_bitstrings is required to define success.")
    dev = resolve_device(device, source, max_age_hours=max_age_hours)
    marked = set(marked_bitstrings)
    cm = cloud_mode(source)
    natives = [compile_for_device(as_circuit(c), dev) for c in candidates]

    rows = []
    for i, nat in enumerate(natives):
        runs = [_amplification(nat, dev, marked, shots, seed + 100 * i + r, cm) for r in range(n_scoring_runs)]
        mean, std = float(np.mean(runs)), float(np.std(runs))
        rows.append({"index": i, "runs": [round(r, 3) for r in runs], "mean": round(mean, 3),
                     "std": round(std, 3), "score": round(mean - variance_penalty * std, 3),
                     "native_two_qubit_gates": sum(1 for g in nat.data if len(g.qubits) == 2
                                                   and g.operation.name != "measure")})
    best = max(rows, key=lambda r: r["score"])
    validation = _amplification(natives[best["index"]], dev, marked, shots, seed + 99991, cm)
    drift = abs(validation - best["mean"]) / max(best["mean"], 1e-9)
    return {
        "winner_index": best["index"], "winner_score": best["score"],
        "validation_amplification": round(validation, 3),
        "validation_warning": (f"Validation run ({validation:.2f}) differs from scoring mean "
                               f"({best['mean']:.2f}) by {drift:.0%}; winner may be less robust than scored."
                               if drift > 0.5 else None),
        "candidates": rows, "device": dev.name, "calibration": dev.provenance,
        "simulator": simulator_used(dev, cm),
    }
