"""Account / quota / budget checks. Read-only API calls; need your own credentials (never stored)."""
from __future__ import annotations

import os

from .sources import SourceUnavailable


def _ibm_service():
    token = os.getenv("IBM_QUANTUM_TOKEN")
    if not token:
        raise SourceUnavailable("IBM_QUANTUM_TOKEN is not set (environment or .env)")
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService
    except ImportError as e:
        raise SourceUnavailable('qiskit-ibm-runtime is not installed (pip install "py-quantum-verifier[live]")') from e
    kwargs = dict(channel=os.getenv("IBM_CHANNEL", "ibm_quantum_platform"), token=token)
    if os.getenv("IBM_INSTANCE"):
        kwargs["instance"] = os.environ["IBM_INSTANCE"]
    return QiskitRuntimeService(**kwargs)


def ibm_account_check(service=None) -> dict:
    """IBM instances this account can reach and its time quota (the free plan is seconds of QPU time, not dollars)."""
    service = service or _ibm_service()
    usage = service.usage()
    remaining = usage.get("usage_remaining_seconds")
    return {"instances": service.instances(),
            "usage": {"seconds_used": usage.get("usage_consumed_seconds"), "seconds_limit": usage.get("usage_limit_seconds"),
                      "seconds_remaining": remaining, "limit_reached": usage.get("usage_limit_reached"),
                      "period": usage.get("usage_period")},
            "zero_quota_warning": bool(remaining is not None and remaining <= 0)}


def ionq_account_check(http_get=None) -> dict:
    """IonQ projects this key can submit to, with budgets; flags $0-budget projects."""
    key = os.getenv("IONQ_API_KEY")
    if not key:
        raise SourceUnavailable("IONQ_API_KEY is not set (environment or .env)")
    if http_get is None:
        import requests
        http_get = lambda url, headers: requests.get(url, headers=headers, timeout=15)  # noqa: E731
    resp = http_get("https://api.ionq.co/v0.3/projects", {"Authorization": f"apiKey {key}"})
    resp.raise_for_status()
    out = []
    for p in resp.json().get("projects", []):
        limit, used = p.get("quotaLimit", 0), p.get("quotaUsage", 0)
        out.append({"project_id": p.get("id"), "name": p.get("name"), "budget_limit_usd": limit,
                    "budget_used_usd": round(used, 2), "budget_remaining_usd": round(limit - used, 2),
                    "allowed_targets": p.get("allowedTargets"), "last_job_run_time": p.get("lastJobRunTime"),
                    "zero_budget_warning": limit == 0})
    zero = [p["name"] for p in out if p["zero_budget_warning"]]
    return {"projects": out,
            "note": (f"WARNING: {len(zero)} accessible project(s) have $0 budget configured: {zero}." if zero else
                     "All accessible projects have a nonzero budget configured.")}
