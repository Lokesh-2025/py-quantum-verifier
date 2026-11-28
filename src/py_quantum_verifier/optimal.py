"""find_optimal_backend: the same circuit on IBM vs IonQ, cost and quality side by side."""
from __future__ import annotations

from .circuits import as_circuit
from .cost import estimate_ionq_cost, estimate_runtime
from .simulation import ideal_counts
from .stats import tvd
from .verify import hardware_aware_simulation


def _ionq_fidelity_proxy(qc, dev, shots, seed) -> dict:
    hw = hardware_aware_simulation(qc, dev, shots, seed)
    if "error" in hw:
        return {"error": hw["error"]}
    ideal = ideal_counts(qc, shots, seed)
    return {"fidelity_proxy": round(1 - tvd(ideal, hw["counts"]), 4),
            "gate_synthesis_check": hw["gate_synthesis_check"], "calibration": dev.provenance}


def find_optimal_backend(circuit, ibm_device: str = "", ionq_device: str = "forte-1", shots: int = 4096, *,
                         source: str = "auto", max_age_hours: float = 6.0, seed: int | None = 1234) -> dict:
    """Side-by-side IBM vs IonQ: cost (IBM free-tier minutes vs IonQ dollars) and quality (IBM analytical
    fidelity estimate vs IonQ noisy-simulation fidelity proxy), plus a recommendation. The two cost units and the
    two quality signals are *not* collapsed into one score, since the asymmetry is real. Either side may fail
    independently (reported in its own entry)."""
    from .devices import resolve_device
    qc = as_circuit(circuit)
    result: dict = {"ibm": None, "ionq": None}
    if ibm_device:
        try:
            dev = resolve_device(ibm_device, source, max_age_hours=max_age_hours)
            est = estimate_runtime(qc, dev, shots)
            hw = hardware_aware_simulation(qc, dev, shots, seed)
            if "error" in hw:
                raise RuntimeError(hw["error"])
            result["ibm"] = {"device": dev.name, "calibration": dev.provenance,
                             "cost": {"unit": "QPU minutes (free-tier quota)", "estimated_minutes": est["total_estimate_mins"],
                                      "pending_jobs_source": est["pending_jobs_source"]},
                             "quality": {"estimated_fidelity": hw.get("estimated_fidelity"), "source": hw["simulation_type"]},
                             "n_two_qubit_gates": hw.get("n_two_qubit_gates")}
        except Exception as e:
            result["ibm"] = {"error": str(e)}
    if ionq_device:
        try:
            dev = resolve_device(ionq_device, source, max_age_hours=max_age_hours)
            cost = estimate_ionq_cost([qc], shots)
            fid = _ionq_fidelity_proxy(qc, dev, shots, seed)
            result["ionq"] = {"device": dev.name, "calibration": dev.provenance,
                              "cost": {"unit": "USD", "estimated_usd_low": cost["estimated_total_usd_low"],
                                       "estimated_usd_high": cost["estimated_total_usd_high"]},
                              "quality": ({"error": fid["error"]} if "error" in fid else
                                          {"fidelity_proxy": fid["fidelity_proxy"],
                                           "source": "noisy simulation vs ideal, device noise model"})}
        except Exception as e:
            result["ionq"] = {"error": str(e)}
    ok = {k: v for k, v in result.items() if v and "error" not in v}
    if not ok:
        result["recommendation"] = "Neither provider produced a usable estimate — check device names and data sources."
    elif len(ok) == 1:
        result["recommendation"] = f"Only {next(iter(ok))} produced a usable estimate for this circuit/device pair."
    else:
        i, o = result["ibm"], result["ionq"]
        ifid = i["quality"].get("estimated_fidelity")
        ofid = o["quality"].get("fidelity_proxy")
        result["recommendation"] = (
            f"IBM ({i['device']}): ~{i['cost']['estimated_minutes']} free-tier QPU minutes, estimated fidelity {ifid}. "
            f"IonQ ({o['device']}): ${o['cost']['estimated_usd_low']}-${o['cost']['estimated_usd_high']}, fidelity "
            f"proxy {ofid}. Cost units differ (free quota minutes vs dollars) and quality signals are computed "
            "differently, so they are reported side by side rather than collapsed into one score.")
    return result
