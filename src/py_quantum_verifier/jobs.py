"""Job submission, status and results, always behind the verifier gate.

Safety design (nothing here is exercised against real hardware by this library's own tests):
* every submission first runs :func:`verify_experiment` and is refused on BLOCK;
* anything that is not a free simulator needs ``confirm_real_hardware=True``;
* budget/quota is checked before submitting, and a recent calibration alert refuses unless confirmed;
* the service/provider handles can be injected, so tests use mocks.
"""
from __future__ import annotations

from ._env import env

import os

from qiskit import qasm2

from . import memory
from .account import _ibm_service, ibm_account_check, ionq_account_check
from .circuits import as_circuit
from .cost import conservative_ionq_cost, estimate_runtime
from .devices import resolve_device
from .history import HistoryUnavailable, get_alerts
from .sources import SourceUnavailable, classify
from .verify import provider_of, verify_experiment

IONQ_SIMULATOR = "ionq_simulator"


def _is_free_simulator(provider: str, device: str) -> bool:
    return provider == "ionq" and device.lower() in ("simulator", IONQ_SIMULATOR)


def _refuse(msg: str, **extra) -> dict:
    return {"submitted": False, "error": msg, **extra}


def submit_job(circuit, device: str, shots: int = 1024, *, expected_marked_bitstrings=None,
               expected_amplification=None, tolerance=None, confirm_real_hardware: bool = False,
               confirm_despite_drift_alert: bool = False, source: str = "auto", max_age_hours: float = 6.0,
               service=None, ionq_provider=None, ionq_http_get=None, sampler_cls=None, _n_submissions: int = 1) -> dict:
    """Verify, check budget/quota, then submit. Returns ``{"submitted": True, "job_id": ...}`` or a refusal.

    IMPORTANT: for real hardware this spends QPU quota (IBM) or money (IonQ). The library's tests never do that.
    """
    shots = max(1, min(int(shots), 20000))
    qc = as_circuit(circuit)
    provider, canon = classify(device)
    if provider not in ("ibm", "ionq"):
        return _refuse(f"'{device}' is not a real IBM/IonQ device name")
    sim = _is_free_simulator(provider, canon)

    verdict = verify_experiment(qc, device if not sim else "ionq-forte-1", shots=shots,
                                expected_marked_bitstrings=expected_marked_bitstrings,
                                expected_amplification=expected_amplification, tolerance=tolerance,
                                source=source, max_age_hours=max_age_hours)
    if verdict.blocked:
        return _refuse(f"Refused by the verifier: {verdict.reason}", verdict=verdict)

    if not sim and not confirm_real_hardware:
        return _refuse(f"'{canon}' is real QPU hardware and consumes "
                       f"{'billed money' if provider == 'ionq' else 'QPU quota'}.",
                       hint="Pass confirm_real_hardware=True to actually submit.", verdict=verdict)

    notes = []
    if provider == "ibm":
        try:
            alerts = get_alerts(canon, days=1)["alerts"]
        except HistoryUnavailable:
            alerts = []
            notes.append("drift-alert check skipped (calibration history unreachable)")
        if alerts and not confirm_despite_drift_alert:
            return _refuse(f"'{canon}' had a recent calibration alert: {alerts[0]['type']} at {alerts[0]['ts']}.",
                           hint="Pass confirm_despite_drift_alert=True to submit anyway.", drift_alert=alerts[0],
                           verdict=verdict)

    if not sim:
        budget = _budget_check(provider, canon, qc, shots, service, ionq_http_get, _n_submissions)
        if budget.get("error"):
            return _refuse(budget["error"], hint=budget.get("hint"), budget=budget, verdict=verdict)
        notes.extend(budget.get("notes", []))

    job_id = _send(provider, canon, qc, shots, service, ionq_provider, sampler_cls)
    extra_ids = [_send(provider, canon, qc, shots, service, ionq_provider, sampler_cls) for _ in range(_n_submissions - 1)]

    pred = None
    if expected_marked_bitstrings and memory.is_enabled():
        amp = verdict.metrics.get("observed_amplification")
        pred = memory.record_prediction(qasm2.dumps(qc) if qc.num_clbits is not None else repr(qc), provider, canon,
                                        amp, expected_marked_bitstrings, source=f"{provider}_submit_job")
        if pred.get("prediction_id"):
            memory.attach_job_id(pred["prediction_id"], job_id)
    return {"submitted": True, "job_id": job_id, "provider": provider, "device": canon, "shots": shots,
            "is_real_hardware": not sim, "verdict": verdict, "memory_prediction": pred, "notes": notes,
            **({"job_ids": [job_id, *extra_ids]} if _n_submissions > 1 else {})}


def _budget_check(provider, name, qc, shots, service, ionq_http_get, n: int = 1) -> dict:
    """Refuse when the estimated cost exceeds what the account can pay; skip (with a note) if it cannot be checked."""
    try:
        if provider == "ibm":
            est = estimate_runtime(qc, name, shots).get("total_estimate_mins", 0) * 60 * n
            remaining = ibm_account_check(service)["usage"]["seconds_remaining"]
            if remaining is not None and est > remaining:
                return {"error": f"Estimated runtime (~{est:.0f}s) exceeds remaining quota ({remaining}s).",
                        "hint": "Wait for the quota period to reset or use an instance with more quota.",
                        "estimated_seconds": round(est, 1), "seconds_remaining": remaining}
            return {"notes": []}
        cost = conservative_ionq_cost(qc) * n
        acct = ionq_account_check(ionq_http_get)
        match = [p for p in acct["projects"] if name in (p.get("allowed_targets") or [])]
        if match and cost > match[0]["budget_remaining_usd"]:
            return {"error": f"Estimated cost (~${cost:.2f}, rough) exceeds remaining budget "
                             f"(${match[0]['budget_remaining_usd']:.2f}) on project '{match[0]['name']}'.",
                    "hint": "Raise the project budget, or reduce circuit complexity (large-angle rzz gets split into "
                            "several native gates, often the real cost driver).",
                    "estimated_cost_usd": round(cost, 2), "budget_remaining_usd": match[0]["budget_remaining_usd"]}
        return {"notes": []}
    except SourceUnavailable as e:
        return {"notes": [f"budget check skipped: {e}"]}


def _send(provider, name, qc, shots, service, ionq_provider, sampler_cls=None) -> str:
    if provider == "ibm":
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        service = service or _ibm_service()
        backend = service.backend(name)
        isa = generate_preset_pass_manager(backend=backend, optimization_level=1).run(qc)
        if sampler_cls is None:
            from qiskit_ibm_runtime import SamplerV2 as sampler_cls
        return sampler_cls(mode=backend).run([isa], shots=shots).job_id()
    if ionq_provider is None:
        key = env("IONQ_API_KEY")
        if not key:
            raise SourceUnavailable("IONQ_API_KEY is not set (environment or .env)")
        from qiskit_ionq import IonQProvider
        ionq_provider = IonQProvider(key)
    from qiskit import transpile
    backend = ionq_provider.get_backend(IONQ_SIMULATOR if _is_free_simulator("ionq", name) else name, gateset="native")
    return backend.run(transpile(qc, backend=backend, optimization_level=1), shots=shots).job_id()


def job_status(job_id: str, provider: str, device: str | None = None, *, service=None, ionq_provider=None) -> dict:
    if provider == "ibm":
        job = (service or _ibm_service()).job(job_id)
        try:
            backend = str(job.backend())
        except Exception:
            backend = None
        return {"job_id": job_id, "provider": "ibm", "status": str(job.status()), "backend": backend}
    backend = _ionq_backend(device, ionq_provider)
    return {"job_id": job_id, "provider": "ionq", "status": str(backend.retrieve_job(job_id).status())}


def _ionq_backend(device, ionq_provider):
    if ionq_provider is None:
        key = env("IONQ_API_KEY")
        if not key:
            raise SourceUnavailable("IONQ_API_KEY is not set (environment or .env)")
        from qiskit_ionq import IonQProvider
        ionq_provider = IonQProvider(key)
    return ionq_provider.get_backend(device or IONQ_SIMULATOR)


def job_results(job_id: str, provider: str, device: str | None = None, *, service=None, ionq_provider=None) -> dict:
    """Counts of a finished job (raises if not finished)."""
    if provider == "ibm":
        job = (service or _ibm_service()).job(job_id)
        data = job.result()[0].data
        reg = next(n for n in dir(data) if not n.startswith("_") and hasattr(getattr(data, n), "get_counts"))
        counts = getattr(data, reg).get_counts()
    else:
        counts = _ionq_backend(device, ionq_provider).retrieve_job(job_id).result().get_counts()
    total = sum(counts.values())
    return {"job_id": job_id, "provider": provider, "counts": dict(counts), "total_shots": total}


def sync_memory_for_job(job_id: str, provider: str, device: str | None = None, **handles) -> dict:
    """Attach a finished job's real amplification to the predictions recorded for it (needs memory enabled)."""
    if not memory.is_enabled():
        return {"synced": False, "reason": "memory disabled"}
    preds = memory.find_predictions_for_job(job_id)
    if not preds:
        return {"synced": False, "reason": f"no recorded predictions linked to job {job_id}"}
    counts = job_results(job_id, provider, device, **handles)["counts"]
    total = sum(counts.values())
    n = len(next(iter(counts)))
    done = []
    for p in preds:
        marked = set(p["marked_bitstrings"] or [])
        if not marked:
            continue
        amp = (sum(c for b, c in counts.items() if b in marked) / total) / (len(marked) / 2 ** n)
        memory.record_real_result(p["prediction_id"], round(amp, 4), job_id)
        done.append({"prediction_id": p["prediction_id"], "real_amplification": round(amp, 4)})
    return {"synced": True, "job_id": job_id, "recorded": done}


def ionq_preflight(circuit, device: str = "qpu.forte-1", shots: int = 1024, *, ionq_http_get=None, **verify_kw) -> dict:
    """Everything short of submitting: verifier gate, cost range, and (if a key is set) budget check."""
    from .cost import estimate_ionq_cost
    qc = as_circuit(circuit)
    verdict = verify_experiment(qc, device, shots=shots, **verify_kw)
    out = {"device": device, "verdict": verdict, "cost": estimate_ionq_cost([qc], shots), "would_submit": verdict.go}
    if not _is_free_simulator("ionq", classify(device)[1]):
        budget = _budget_check("ionq", classify(device)[1], qc, shots, None, ionq_http_get)
        out["budget"] = budget
        if budget.get("error"):
            out["would_submit"] = False
    return out


def cancel_job(job_id: str, *, service=None) -> dict:
    """Cancel an IBM job (never submits anything)."""
    (service or _ibm_service()).job(job_id).cancel()
    return {"job_id": job_id, "cancel_requested": True}


def list_jobs(limit: int = 10, *, service=None) -> dict:
    """Most recent IBM jobs on this account."""
    jobs = (service or _ibm_service()).jobs(limit=limit)
    return {"jobs": [{"job_id": j.job_id(), "status": str(j.status())} for j in jobs]}
