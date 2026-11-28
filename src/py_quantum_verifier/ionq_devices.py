"""IonQ device list and ranking: live (your IonQ key, read-only) or the public snapshot database.

``source="auto"`` uses live data when ``IONQ_API_KEY`` is set and falls back to the snapshot (at most
``max_age_hours`` old); an explicit ``"live"`` / ``"snapshot"`` raises :class:`SourceUnavailable` instead of falling
back. Every result says which source it used and how old the data is. Read-only: nothing is ever submitted.
"""
from __future__ import annotations

from datetime import datetime, timezone

from . import turso
from ._env import env
from .calibration import parse_utc, utcnow
from .sources import DEFAULT_MAX_AGE_HOURS, SourceUnavailable, ionq_url



def _http(http_get):
    if http_get is not None:
        return http_get
    import requests
    return lambda url, headers: requests.get(url, headers=headers, timeout=15)


def _live_backends(http_get) -> list[dict]:
    key = env("IONQ_API_KEY")
    if not key:
        raise SourceUnavailable("IONQ_API_KEY is not set (environment or .env)")
    get = _http(http_get)
    h = {"Authorization": f"apiKey {key}"}
    try:
        r = get(ionq_url("/backends"), h)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        raise SourceUnavailable(f"IonQ live lookup failed: {e}") from e


def _snapshot_rows(max_age_hours: float) -> tuple[list[dict], float | None]:
    try:
        rows = turso.execute(
            "SELECT name, status, avg_queue_time, fidelity_1q_mean, fidelity_2q_median, fidelity_spam_median, "
            "time_2q_s, ts FROM ionq_extras WHERE id IN (SELECT MAX(id) FROM ionq_extras GROUP BY name)")
    except turso.RemoteUnavailable as e:
        raise SourceUnavailable(f"snapshot database unreachable: {e}") from e
    if not rows:
        raise SourceUnavailable("snapshot database has no IonQ devices")
    newest = max(parse_utc(str(r[7])) for r in rows)
    age = (utcnow() - newest).total_seconds() / 3600
    if age > max_age_hours:
        raise SourceUnavailable(f"IonQ snapshot is {age:.1f}h old (limit {max_age_hours:g}h; raise max_age_hours "
                                "to accept older data)")
    out = [{"name": r[0], "status": r[1], "queue_time_minutes": r[2], "one_qubit_fidelity_mean": r[3],
            "two_qubit_fidelity_mean": r[4], "spam_fidelity_mean": r[5], "two_qubit_gate_seconds": r[6],
            "snapshot_ts": str(r[7])} for r in rows]
    return out, round(age, 2)


def _resolve(source: str, max_age_hours: float, http_get):
    """Returns (source_used, age_hours, payload) where payload is raw live backends or snapshot rows."""
    if source not in ("auto", "live", "snapshot"):
        raise ValueError("source must be one of: auto, live, snapshot")
    why = None
    if source in ("auto", "live"):
        try:
            return "live", 0.0, _live_backends(http_get)
        except SourceUnavailable as e:
            if source == "live":
                raise
            why = str(e)
    try:
        rows, age = _snapshot_rows(max_age_hours)
        return "snapshot", age, rows
    except SourceUnavailable as e:
        if source == "snapshot":
            raise
        raise SourceUnavailable(f"No IonQ device data available (live: {why}; snapshot: {e})") from e


def ionq_devices(*, source: str = "auto", max_age_hours: float = DEFAULT_MAX_AGE_HOURS, http_get=None) -> dict:
    """All IonQ backends and simulators with status (live), or the devices in the snapshot database."""
    used, age, payload = _resolve(source, max_age_hours, http_get)
    if used == "live":
        devices = []
        for b in payload:
            name = b.get("backend", b.get("name", "unknown"))
            status = b.get("status")
            devices.append({"name": name, "num_qubits": b.get("qubits"), "available": status == "available",
                            "status": status, "type": "simulator" if "simulator" in name else "hardware",
                            "provider": "IonQ", "technology": "trapped-ion"})
    else:
        devices = [{"name": d["name"], "num_qubits": None, "available": d["status"] == "available",
                    "status": d["status"], "type": "simulator" if "simulator" in d["name"] else "hardware",
                    "provider": "IonQ", "technology": "trapped-ion"} for d in payload]
    return {"source": used, "data_age_hours": age, "fetched_at": str(utcnow()), "devices": devices}


def ionq_compare_devices(*, source: str = "auto", max_age_hours: float = DEFAULT_MAX_AGE_HOURS, http_get=None) -> dict:
    """Rank IonQ's available QPUs by two-qubit fidelity (highest first), with live or snapshot characterization."""
    used, age, payload = _resolve(source, max_age_hours, http_get)
    devices = []
    if used == "live":
        get = _http(http_get)
        h = {"Authorization": f"apiKey {env('IONQ_API_KEY')}"}
        for b in payload:
            name = b.get("backend", "")
            if "simulator" in name.lower() or b.get("status") != "available" or not b.get("characterization_url"):
                continue
            url = b["characterization_url"]
            try:
                resp = get(ionq_url(url), h)
                if getattr(resp, "status_code", 200) != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}")
                char = resp.json()
            except Exception as e:
                char = {"_error": str(e)}
            fid, timing = char.get("fidelity", {}), char.get("timing", {})
            devices.append({"name": name, "location": b.get("location"), "qubits": b.get("qubits"),
                            "queue_time_minutes": b.get("average_queue_time"),
                            "two_qubit_fidelity_mean": (fid.get("2q") or {}).get("mean"),
                            "one_qubit_fidelity_mean": (fid.get("1q") or {}).get("mean"),
                            "spam_fidelity_mean": (fid.get("spam") or {}).get("mean"),
                            "t1_seconds": timing.get("t1"), "t2_seconds": timing.get("t2"),
                            "two_qubit_gate_seconds": timing.get("2q"),
                            **({"characterization_error": char["_error"]} if "_error" in char else {})})
    else:
        devices = [{k: v for k, v in d.items() if k != "snapshot_ts"} for d in payload
                   if d["status"] == "available" and "simulator" not in d["name"].lower()]
    devices.sort(key=lambda d: d.get("two_qubit_fidelity_mean") or 0, reverse=True)
    for rank, d in enumerate(devices, 1):
        d["rank_by_two_qubit_fidelity"] = rank
    return {"source": used, "data_age_hours": age, "devices": devices,
            "ranked_by": "two_qubit_fidelity_mean (highest first)"}
