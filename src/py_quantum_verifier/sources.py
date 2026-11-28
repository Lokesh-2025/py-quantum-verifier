"""Resolve a device name to calibration data: live > snapshot > built-in, always reported.

* ``live``     – your IBM token / IonQ key and internet; read-only calls only.
* ``snapshot`` – the public history database (no keys, needs internet), used
                 only if the data is at most ``max_age_hours`` old.
* ``builtin``  – typical-number presets, no network.

``source="auto"`` tries them in that order and records why it fell through.
An explicit ``source="live"`` / ``"snapshot"`` never falls back: it raises.
"""
from __future__ import annotations

from ._env import env

import os
import time
from datetime import datetime, timezone

from . import turso
from .calibration import Calibration, parse_utc, utcnow

DEFAULT_MAX_AGE_HOURS = 6.0
_CACHE_TTL_S = 900
_NEG_TTL_S = 60
_cache: dict[tuple, tuple[float, Calibration]] = {}
_neg_cache: dict[str, tuple[float, str]] = {}


class SourceUnavailable(RuntimeError):
    """An explicitly requested data source could not be used."""


def clear_cache() -> None:
    _cache.clear()
    _neg_cache.clear()


# ---------------------------------------------------------------- naming
_IONQ_ALIASES = {"forte-1": "qpu.forte-1", "forte1": "qpu.forte-1", "forte-enterprise-1": "qpu.forte-enterprise-1",
                 "forte-enterprise": "qpu.forte-enterprise-1", "aria-1": "qpu.aria-1", "aria-2": "qpu.aria-2",
                 "forte-enterprise-3": "qpu.forte-enterprise-3", "simulator": "simulator", "ionq_simulator": "simulator"}


def classify(name: str) -> tuple[str, str]:
    """Return (provider, canonical_name). provider: ibm | ionq | preset | unknown."""
    key = name.strip().lower()
    if key in ("ibm-heron", "ionq-forte-1", "ideal"):
        return "preset", key
    if key.startswith("ibm_"):
        return "ibm", key
    if key.startswith("qpu.") or key in _IONQ_ALIASES:
        return "ionq", _IONQ_ALIASES.get(key, key)
    return "unknown", key


# ---------------------------------------------------------------- snapshot
def _f(v):
    return None if v is None else float(v)


def _snapshot_ibm(name: str) -> Calibration:
    dev = turso.execute(
        "SELECT ts, num_qubits, last_calibration_dt FROM device_snapshots "
        "WHERE name = ? AND last_calibration_dt IS NOT NULL ORDER BY ts DESC LIMIT 1", (name,))
    if not dev:
        raise SourceUnavailable(f"no calibration snapshot for '{name}' in the history database")
    ts, n_qubits, last_cal = dev[0]
    cal = Calibration(device=name, provider="ibm", source="snapshot", num_qubits=n_qubits,
                      measured_at=str(parse_utc(last_cal)) if last_cal else None)
    polled: list[str] = []

    ro_times: list = []
    pair_times: list = []
    for qi, prop, val, polled_at, vendor_at in turso.execute(
            "SELECT qubit_index, property_name, value, polled_at, vendor_measured_at FROM qubit_snapshots "
            "WHERE device_name = ? AND id IN (SELECT MAX(id) FROM qubit_snapshots "
            "WHERE device_name = ? GROUP BY qubit_index, property_name)", (name, name)):
        polled.append(polled_at)
        if prop == "readout_error" and vendor_at:
            ro_times.append(parse_utc(str(vendor_at)))
        if val is None:
            continue
        {"T1": cal.t1_us, "T2": cal.t2_us, "readout_error": cal.readout_error,
         "prob_meas0_prep1": cal.prob_meas0_prep1, "prob_meas1_prep0": cal.prob_meas1_prep0}.get(prop, {})[int(qi)] = float(val)
    # T1/T2 are stored in the vendor's unit; the device rows store microseconds
    # (median_t1_us), so treat values < 1 as seconds.
    for d in (cal.t1_us, cal.t2_us):
        for k, v in list(d.items()):
            if v < 1:
                d[k] = v * 1e6

    edges = set()
    for q1, q2, gate, prop, val, polled_at, vendor_at in turso.execute(
            "SELECT qubit1, qubit2, gate_name, property_name, value, polled_at, vendor_measured_at FROM pair_snapshots "
            "WHERE device_name = ? AND gate_name = 'cz' AND id IN (SELECT MAX(id) FROM pair_snapshots "
            "WHERE device_name = ? AND gate_name = 'cz' GROUP BY qubit1, qubit2, property_name)", (name, name)):
        polled.append(polled_at)
        if prop == "gate_error" and vendor_at:
            pair_times.append(parse_utc(str(vendor_at)))
        k = (int(q1), int(q2))
        edges.add(k)
        if val is None:
            continue
        if prop == "gate_error":
            cal.pair_error[k] = float(val)
        elif prop == "gate_length":
            cal.pair_length_ns[k] = float(val) * (1e9 if float(val) < 1e-3 else 1.0)
    cal.coupling_edges = sorted(edges) or None

    for qi, gate, prop, val in turso.execute(
            "SELECT qubit_index, gate_name, property_name, value FROM gate1q_snapshots "
            "WHERE device_name = ? AND gate_name IN ('sx','x') AND id IN (SELECT MAX(id) FROM gate1q_snapshots "
            "WHERE device_name = ? AND gate_name IN ('sx','x') GROUP BY qubit_index, gate_name, property_name)",
            (name, name)):
        if val is None:
            continue
        if prop == "gate_error":
            cal.gate1q_error[(int(qi), gate)] = float(val)
        elif prop == "gate_length":
            cal.gate1q_length_ns[(int(qi), gate)] = float(val) * (1e9 if float(val) < 1e-3 else 1.0)

    cal.readout_measured_at = str(max(t for t in ro_times if t)) if any(ro_times) else None
    cal.pair_measured_at = str(max(t for t in pair_times if t)) if any(pair_times) else None
    cal.fetched_at = str(max((parse_utc(p) for p in polled if p), default=parse_utc(ts)))
    if not cal.coupling_edges or not cal.pair_error:
        raise SourceUnavailable(f"snapshot for '{name}' has no usable two-qubit calibration")
    return cal


def _snapshot_ionq(name: str) -> Calibration:
    rows = turso.execute(
        "SELECT ts, status, fidelity_1q_mean, fidelity_2q_median, fidelity_spam_median, "
        "characterization_date FROM ionq_extras WHERE name = ? AND fidelity_2q_median IS NOT NULL "
        "ORDER BY ts DESC LIMIT 1", (name,))
    if not rows:
        raise SourceUnavailable(f"no calibration snapshot for '{name}' in the history database")
    ts, status, f1, f2, fspam, char_date = rows[0]
    measured = None
    if char_date:
        try:
            measured = str(datetime.fromtimestamp(int(char_date), tz=timezone.utc))
        except (TypeError, ValueError):
            measured = None
    cal = Calibration(device=name, provider="ionq", source="snapshot", measured_at=measured,
                      fetched_at=str(parse_utc(ts)), status=status,
                      p1=max(0.0, 1 - float(f1)) if f1 is not None else None,
                      p2=max(0.0, 1 - float(f2)),
                      readout=max(0.0, 1 - float(fspam)) if fspam is not None else None)
    if status and status != "available":
        cal.note = f"device status: {status}"
    return cal


def fetch_snapshot(name: str) -> Calibration:
    provider, canon = classify(name)
    if provider == "ibm":
        return _snapshot_ibm(canon)
    if provider == "ionq":
        return _snapshot_ionq(canon)
    raise SourceUnavailable(f"'{name}' is not a known IBM or IonQ device name")


# ---------------------------------------------------------------- live
def live_available(provider: str) -> str | None:
    """None if live access looks possible, else the reason it is not."""
    if provider == "ibm":
        if not env("IBM_QUANTUM_TOKEN"):
            return "IBM_QUANTUM_TOKEN is not set"
        try:
            import qiskit_ibm_runtime  # noqa: F401
        except ImportError:
            return 'qiskit-ibm-runtime is not installed (pip install "py-quantum-verifier[live]")'
        return None
    if provider == "ionq":
        return None if env("IONQ_API_KEY") else "IONQ_API_KEY is not set"
    return f"no live source for provider '{provider}'"


def calibration_from_properties(name: str, props, coupling_edges) -> Calibration:
    """Build a Calibration from a Qiskit BackendProperties-like object (duck-typed)."""
    n = len(props.qubits)
    cal = Calibration(device=name, provider="ibm", source="live", num_qubits=n,
                      measured_at=str(props.last_update_date.astimezone(timezone.utc)) if props.last_update_date else None,
                      fetched_at=str(utcnow()),
                      coupling_edges=sorted({(int(a), int(b)) for a, b in coupling_edges}) if coupling_edges else None)
    for q in range(n):
        for attr, store, scale in (("t1", cal.t1_us, 1e6), ("t2", cal.t2_us, 1e6)):
            try:
                v = getattr(props, attr)(q)
                if v is not None:
                    store[q] = float(v) * scale
            except Exception:
                pass
        try:
            ro = props.readout_error(q)
            if ro is not None:
                cal.readout_error[q] = float(ro)
        except Exception:
            pass
    for g in props.gates:
        if not g.parameters:
            continue
        err = next((float(p.value) for p in g.parameters if p.name == "gate_error"), None)
        length = next((float(p.value) for p in g.parameters if p.name == "gate_length"), None)
        if g.gate in ("cz", "cx", "ecr") and len(g.qubits) == 2:
            k = (int(g.qubits[0]), int(g.qubits[1]))
            if err is not None:
                cal.pair_error[k] = err
            if length is not None:
                cal.pair_length_ns[k] = length * 1e9
        elif g.gate in ("sx", "x") and len(g.qubits) == 1 and err is not None:
            cal.gate1q_error[(int(g.qubits[0]), g.gate)] = err
    return cal


def _live_ibm(name: str) -> Calibration:
    from qiskit_ibm_runtime import QiskitRuntimeService
    kwargs = dict(channel=env("IBM_CHANNEL", "ibm_quantum_platform"), token=env("IBM_QUANTUM_TOKEN"))
    if env("IBM_INSTANCE"):
        kwargs["instance"] = env("IBM_INSTANCE")
    backend = QiskitRuntimeService(**kwargs).backend(name)  # read-only
    props = backend.properties()
    if props is None:
        raise SourceUnavailable(f"{name} reports no calibration data")
    cmap = backend.coupling_map
    return calibration_from_properties(name, props, list(cmap.get_edges()) if cmap is not None else None)


IONQ_API = "https://api.ionq.co/v0.3"


def ionq_url(path: str) -> str:
    """Full IonQ API address. Absolute URLs are used as given; relative paths (what IonQ returns, e.g.
    ``/characterizations/<id>``) need the ``/v0.3`` version prefix, without which the API answers 401."""
    if path.startswith(("http://", "https://")):
        return path
    return IONQ_API + "/" + path.lstrip("/")


def _parse_ionq_date(v):
    """IonQ characterization ``date``: epoch seconds, or an ISO string. Returns a UTC string or None."""
    if v in (None, ""):
        return None
    try:
        return str(datetime.fromtimestamp(float(v), tz=timezone.utc))
    except (TypeError, ValueError):
        dt = parse_utc(str(v))
        return str(dt) if dt else None


def _live_ionq(name: str) -> Calibration:
    import requests
    h = {"Authorization": "apiKey " + env("IONQ_API_KEY")}
    r = requests.get(ionq_url("/backends"), headers=h, timeout=15)
    r.raise_for_status()
    entry = next((b for b in r.json() if b.get("backend", b.get("name")) == name), None)
    if entry is None:
        raise SourceUnavailable(f"IonQ backend '{name}' not found")
    cal = Calibration(device=name, provider="ionq", source="live", fetched_at=str(utcnow()),
                      status=entry.get("status"), num_qubits=entry.get("qubits"))
    url = entry.get("characterization_url")
    if url:
        cr = requests.get(ionq_url(url), headers=h, timeout=15)
        try:
            cr.raise_for_status()
        except Exception as e:
            raise SourceUnavailable(f"IonQ characterization request failed for '{name}': {e}") from e
        c = cr.json()
        fid = c.get("fidelity", {})
        mean = lambda k: (fid.get(k) or {}).get("mean")  # noqa: E731
        if mean("2q") is not None:
            cal.p2 = max(0.0, 1 - float(mean("2q")))
        if mean("1q") is not None:
            cal.p1 = max(0.0, 1 - float(mean("1q")))
        if mean("spam") is not None:
            cal.readout = max(0.0, 1 - float(mean("spam")))
        cal.measured_at = _parse_ionq_date(c.get("date"))
    if cal.p2 is None:
        raise SourceUnavailable(f"IonQ backend '{name}' returned no characterization data")
    return cal


# ---------------------------------------------------------------- resolve
_reasons: dict[str, str] = {}


def last_fallback_reason(device: str) -> str:
    return _reasons.get(device, "")


def resolve_calibration(device: str, source: str = "auto", *,
                        max_age_hours: float = DEFAULT_MAX_AGE_HOURS) -> Calibration | None:
    """Return calibration for ``device``, or None meaning "use the built-in preset".

    None is only returned for ``source`` in ("auto", "builtin"); the reason for
    falling through is available from :func:`last_fallback_reason`. An explicit
    ``"live"`` or ``"snapshot"`` raises :class:`SourceUnavailable` instead.
    """
    if source not in ("auto", "live", "snapshot", "builtin"):
        raise ValueError("source must be one of: auto, live, snapshot, builtin")
    provider, canon = classify(device)
    if source == "builtin":
        _reasons[device] = "built-in requested"
        return None
    if provider == "preset":
        if source == "auto":
            _reasons[device] = "named preset (always built-in; pass source= to use real data)"
            return None
        raise SourceUnavailable(f"'{device}' is a built-in preset, not a real device; use e.g. 'ibm_fez'")
    if provider == "unknown":
        if source == "auto":
            _reasons[device] = f"'{device}' is not a recognised IBM/IonQ device name"
            return None
        raise SourceUnavailable(f"'{device}' is not a recognised IBM/IonQ device name")

    key = (canon, source, max_age_hours)
    hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < _CACHE_TTL_S:
        return hit[1]

    reasons: list[str] = []
    if source in ("auto", "live"):
        why = live_available(provider)
        if why is None:
            try:
                cal = _live_ibm(canon) if provider == "ibm" else _live_ionq(canon)
                _cache[key] = (time.monotonic(), cal)
                return cal
            except Exception as e:
                why = f"live lookup failed: {e}"
        if source == "live":
            raise SourceUnavailable(f"live data unavailable for {canon}: {why}")
        reasons.append(f"live: {why}")

    if source in ("auto", "snapshot"):
        neg = _neg_cache.get(canon)
        if neg and time.monotonic() - neg[0] < _NEG_TTL_S and source == "auto":
            reasons.append(neg[1])
        else:
            try:
                cal = fetch_snapshot(canon)
                age = cal.age_hours()
                if age is not None and age > max_age_hours:
                    raise SourceUnavailable(
                        f"snapshot for {canon} is {age:.1f}h old (limit {max_age_hours:g}h; "
                        "raise max_age_hours to accept older data)")
                _cache[key] = (time.monotonic(), cal)
                return cal
            except (SourceUnavailable, turso.RemoteUnavailable) as e:
                msg = f"snapshot: {e}"
                if isinstance(e, turso.RemoteUnavailable):
                    _neg_cache[canon] = (time.monotonic(), msg)
                if source == "snapshot":
                    raise SourceUnavailable(str(e)) from e
                reasons.append(msg)

    _reasons[device] = "; ".join(reasons) or "no data source available"
    return None
