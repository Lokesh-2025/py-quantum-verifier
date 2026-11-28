"""Reproducibility experiments: run the same circuit N times and score how consistent the results are.

``start_repro_experiment`` submits jobs, so it goes through exactly the same gate as :func:`submit_job`: the
verifier must not BLOCK, real hardware needs ``confirm_real_hardware=True``, and quota / budget is checked for *all*
N runs up front. This library's tests only ever use mock handles.
"""
from __future__ import annotations

import math

from qiskit import qasm2

from . import memory
from .circuits import as_circuit
from .jobs import job_results, job_status, submit_job
from .sources import SourceUnavailable, resolve_calibration


def _epoch(device: str) -> str | None:
    """Vendor calibration timestamp in force when the runs were submitted (None if not known)."""
    try:
        cal = resolve_calibration(device, "auto")
    except SourceUnavailable:
        return None
    return cal.measured_at if cal is not None else None


def start_repro_experiment(circuit, device: str, n_runs: int = 5, shots: int = 1024, *,
                           confirm_real_hardware: bool = False, confirm_despite_drift_alert: bool = False,
                           source: str = "auto", max_age_hours: float = 6.0, service=None, ionq_provider=None,
                           ionq_http_get=None, sampler_cls=None) -> dict:
    """Submit the same circuit ``n_runs`` times (verifier-gated). Returns the job ids and, if local memory is
    enabled, an ``experiment_id`` that :func:`repro_score` can use; otherwise pass ``job_ids`` to it directly."""
    n_runs = max(2, int(n_runs))
    qc = as_circuit(circuit)
    res = submit_job(qc, device, shots, confirm_real_hardware=confirm_real_hardware,
                     confirm_despite_drift_alert=confirm_despite_drift_alert, source=source,
                     max_age_hours=max_age_hours, service=service, ionq_provider=ionq_provider,
                     ionq_http_get=ionq_http_get, sampler_cls=sampler_cls, _n_submissions=n_runs)
    if not res.get("submitted"):
        return {"started": False, **{k: v for k, v in res.items() if k != "submitted"}}
    provider, canon = res["provider"], res["device"]
    epoch = _epoch(canon)
    try:
        qasm = qasm2.dumps(qc)
    except Exception:
        qasm = repr(qc)
    exp_id = memory.create_repro_experiment(provider, canon, qasm, n_runs, shots)
    for i, jid in enumerate(res["job_ids"]):
        memory.add_repro_run(exp_id, i, jid, epoch)
    return {"started": True, "experiment_id": exp_id, "provider": provider, "device": canon, "n_runs": n_runs,
            "shots": shots, "job_ids": res["job_ids"], "calibration_epoch": epoch, "verdict": res["verdict"],
            "is_real_hardware": res["is_real_hardware"], "notes": res["notes"] + (
                [] if exp_id is not None else ["memory is off, so no experiment_id was stored: pass job_ids= to "
                                               "repro_score (or call memory.enable(path) before starting)"])}


def _scores(all_counts: list[dict]) -> dict:
    keys = set().union(*all_counts)
    dists = []
    for c in all_counts:
        total = sum(c.values()) or 1
        dists.append({k: c.get(k, 0) / total for k in keys})
    mean = {k: sum(d[k] for d in dists) / len(dists) for k in keys}
    eps = 1e-10
    kls = [sum(d[k] * math.log((d[k] + eps) / (mean[k] + eps)) for k in keys if d[k] > 0) for d in dists]
    avg_kl = sum(kls) / len(kls)
    score = round(max(0.0, 1.0 - avg_kl / 0.5), 3)
    top = max(mean, key=mean.get)
    return {"reproducibility_score": score,
            "verdict": "RELIABLE" if score >= 0.9 else "MARGINAL" if score >= 0.7 else "UNRELIABLE",
            "top_bitstring": top, "top_bitstring_mean_probability": round(mean[top], 4),
            "avg_kl_divergence": round(avg_kl, 6)}


def repro_score(experiment_id: int | None = None, *, job_ids: list[str] | None = None, provider: str | None = None,
                device: str | None = None, service=None, ionq_provider=None) -> dict:
    """0-1 reproducibility score of repeat runs (1 - mean KL divergence from the mean distribution / 0.5).

    RELIABLE >= 0.9, MARGINAL >= 0.7, else UNRELIABLE. Give either a stored ``experiment_id`` (memory enabled) or
    ``job_ids`` plus ``provider`` ("ibm"/"ionq"). Runs that have not finished are reported as pending.
    """
    handles = dict(service=service, ionq_provider=ionq_provider)
    stored = None
    if experiment_id is not None:
        if not memory.is_enabled():
            raise ValueError("experiment_id needs local memory (memory.enable(path)); or pass job_ids= and provider=")
        stored = memory.get_repro_experiment(experiment_id)
        if stored is None:
            return {"error": f"Experiment {experiment_id} not found."}
        provider, device = stored["provider"], stored["device"]
        runs = stored["runs"]
    elif job_ids:
        if provider is None:
            raise ValueError("provider ('ibm' or 'ionq') is required with job_ids")
        runs = [{"run_index": i, "job_id": j, "counts": None, "calibration_epoch": None} for i, j in enumerate(job_ids)]
    else:
        raise ValueError("give experiment_id or job_ids")

    all_counts, pending, epochs = [], [], set()
    for r in runs:
        if r["calibration_epoch"]:
            epochs.add(r["calibration_epoch"])
        if r["counts"]:
            all_counts.append(r["counts"])
            continue
        try:
            st = str(job_status(r["job_id"], provider, device, **handles)["status"]).upper()
            if "DONE" not in st:
                pending.append(r["run_index"])
                continue
            counts = job_results(r["job_id"], provider, device, **handles)["counts"]
        except Exception:
            pending.append(r["run_index"])
            continue
        all_counts.append(counts)
        if experiment_id is not None:
            memory.save_repro_counts(experiment_id, r["run_index"], counts)
    base = {"experiment_id": experiment_id, "device": device}
    if pending:
        return {**base, "status": "incomplete", "completed_runs": len(all_counts), "pending_runs": pending}
    if len(all_counts) < 2:
        return {**base, "status": "incomplete", "completed_runs": len(all_counts),
                "note": "need at least 2 completed runs to score reproducibility"}
    if experiment_id is not None:
        memory.finish_repro_experiment(experiment_id)
    return {**base, "n_runs": len(all_counts), **_scores(all_counts),
            "calibration_drifted_between_runs": len(epochs) > 1}
