"""Historical calibration data: device_history, device_profile, device_on_date, get_alerts,
check_chip_identity, best_qubits, best_qubits_for_reproducibility, compare_devices.

History lives in the shared snapshot database (read-only HTTPS). With no internet
these raise :class:`HistoryUnavailable` — there is no built-in history to fall back to,
and the message says so rather than returning invented data.
"""
from __future__ import annotations

import statistics

import numpy as np

from . import turso
from .calibration import parse_utc, utcnow
from .sources import SourceUnavailable, classify, resolve_calibration


class HistoryUnavailable(SourceUnavailable):
    """Historical data needs the snapshot database, which could not be reached."""


def _q(sql: str, params: tuple = ()) -> list:
    try:
        return turso.execute(sql, params)
    except turso.RemoteUnavailable as e:
        raise HistoryUnavailable(f"{e}. Historical calibration data has no offline fallback.") from e


def _name(device: str) -> str:
    provider, canon = classify(device)
    if provider not in ("ibm", "ionq"):
        raise ValueError(f"'{device}' is not a real IBM/IonQ device name (history exists only for real devices)")
    return canon


_SNAPSHOT_SRC = "snapshot database (shared calibration history)"


def device_history(device: str, days: int = 7) -> dict:
    """Calibration snapshots over the last ``days`` days."""
    name = _name(device)
    cols = ["ts", "num_qubits", "operational", "pending_jobs", "avg_cx_error", "avg_readout_error",
            "median_t1_us", "median_t2_us", "qubit_yield_fraction", "day_of_week", "hour_utc",
            "processor_family", "backend_version", "last_calibration_dt", "clops_h",
            "quantum_volume", "avg_2q_gate_duration_ns", "avg_prob_meas0_prep1", "avg_prob_meas1_prep0"]
    rows = _q(f"SELECT {', '.join(cols)} FROM device_snapshots WHERE name = ? "
              "AND ts >= datetime('now', ? || ' days') ORDER BY ts ASC", (name, f"-{days}"))
    return {"device": name, "days": days, "source": _SNAPSHOT_SRC,
            "snapshots": [dict(zip(cols, r)) for r in rows]}


def device_profile(device: str) -> dict:
    """Most recent complete hardware profile (prefers the latest full calibration row)."""
    name = _name(device)
    rows = _q("SELECT * FROM device_snapshots WHERE name = ? AND last_calibration_dt IS NOT NULL "
              "ORDER BY ts DESC LIMIT 1", (name,)) or _q(
        "SELECT * FROM device_snapshots WHERE name = ? ORDER BY ts DESC LIMIT 1", (name,))
    if not rows:
        raise SourceUnavailable(f"No snapshot found for '{name}'.")
    cols = turso.columns("device_snapshots")
    return {**dict(zip(cols, rows[0])), "source": _SNAPSHOT_SRC}


def device_on_date(device: str, date: str) -> dict:
    """Historical stats for one past date (YYYY-MM-DD, UTC)."""
    name = _name(device)
    rows = _q("SELECT ts, operational, pending_jobs, avg_cx_error, avg_readout_error FROM device_snapshots "
              "WHERE name = ? AND date(ts) = ? ORDER BY ts ASC", (name, date))
    if not rows:
        return {"device": name, "date": date, "found": False, "source": _SNAPSHOT_SRC,
                "note": "No snapshots found for this device on this date."}

    def avg(i):
        vals = [r[i] for r in rows if r[i] is not None]
        return round(sum(vals) / len(vals), 5) if vals else None

    return {"device": name, "date": date, "found": True, "source": _SNAPSHOT_SRC,
            "snapshots_that_day": len(rows), "first_snapshot": rows[0][0], "last_snapshot": rows[-1][0],
            "avg_pending_jobs": avg(2), "avg_cx_error": avg(3), "avg_readout_error": avg(4)}


_ALERT_SQL = """
WITH ranked AS (
    SELECT name, ts, median_t1_us, median_t2_us, avg_cx_error, avg_readout_error,
        LAG(median_t1_us) OVER (PARTITION BY name ORDER BY ts) AS prev_t1,
        LAG(median_t2_us) OVER (PARTITION BY name ORDER BY ts) AS prev_t2,
        LAG(avg_cx_error) OVER (PARTITION BY name ORDER BY ts) AS prev_cx,
        LAG(avg_readout_error) OVER (PARTITION BY name ORDER BY ts) AS prev_ro
    FROM device_snapshots WHERE ts >= datetime('now', ? || ' days') {name_filter}
)
SELECT name, ts, median_t1_us, prev_t1, median_t2_us, prev_t2, avg_cx_error, prev_cx, avg_readout_error, prev_ro
FROM ranked
WHERE (prev_t1 IS NOT NULL AND prev_t1 > 0 AND (prev_t1 - median_t1_us) / prev_t1 > 0.20)
   OR (prev_t2 IS NOT NULL AND prev_t2 > 0 AND (prev_t2 - median_t2_us) / prev_t2 > 0.20)
   OR (prev_cx IS NOT NULL AND prev_cx > 0 AND (avg_cx_error - prev_cx) / prev_cx > 0.20)
   OR (prev_ro IS NOT NULL AND prev_ro > 0 AND (avg_readout_error - prev_ro) / prev_ro > 0.20)
ORDER BY ts DESC LIMIT 100
"""


def get_alerts(device: str = "", days: int = 7) -> dict:
    """Calibration drift alerts: T1/T2 drops and cx/readout-error spikes of more than 20% between snapshots."""
    params: list = [f"-{max(1, int(days))}"]
    name_filter = ""
    if device:
        name_filter = "AND name = ?"
        params.append(_name(device))
    rows = _q(_ALERT_SQL.format(name_filter=name_filter), tuple(params))
    alerts = []
    for name, ts, t1, p_t1, t2, p_t2, cx, p_cx, ro, p_ro in rows:
        if p_t1 and p_t1 > 0 and (p_t1 - t1) / p_t1 > 0.20:
            alerts.append({"ts": ts, "device": name, "type": "t1_drop",
                           "message": f"{name} T1 dropped {round((p_t1 - t1) / p_t1 * 100, 1)}%"})
        if p_t2 and p_t2 > 0 and (p_t2 - t2) / p_t2 > 0.20:
            alerts.append({"ts": ts, "device": name, "type": "t2_drop",
                           "message": f"{name} T2 dropped {round((p_t2 - t2) / p_t2 * 100, 1)}%"})
        if p_cx and p_cx > 0 and (cx - p_cx) / p_cx > 0.20:
            alerts.append({"ts": ts, "device": name, "type": "cx_error_spike",
                           "message": f"{name} cx_error spiked {round((cx - p_cx) / p_cx * 100, 1)}%"})
        if p_ro and p_ro > 0 and (ro - p_ro) / p_ro > 0.20:
            alerts.append({"ts": ts, "device": name, "type": "readout_error_spike",
                           "message": f"{name} readout_error spiked {round((ro - p_ro) / p_ro * 100, 1)}%"})
    alerts.sort(key=lambda a: a["ts"], reverse=True)
    out = {"source": _SNAPSHOT_SRC, "period_days": days, "alerts": alerts}
    out["total"] = len(alerts)
    if not alerts:
        out["message"] = f"No alerts in the last {days} day(s)"
    return out


def _fingerprint(name: str, as_of: str | None = None) -> dict:
    cutoff = as_of or "9999-12-31"
    vals: dict[int, dict] = {}
    for prop in ("T1", "T2", "readout_error"):
        for qi, v in _q(
                "SELECT qubit_index, value FROM qubit_snapshots WHERE device_name = ? AND property_name = ? "
                "AND vendor_measured_at <= ? AND id IN (SELECT MAX(id) FROM qubit_snapshots WHERE device_name = ? "
                "AND property_name = ? AND vendor_measured_at <= ? GROUP BY qubit_index)",
                (name, prop, cutoff, name, prop, cutoff)):
            vals.setdefault(int(qi), {})[prop.lower()] = v
    errs: dict[int, list] = {}
    for q1, q2, v in _q(
            "SELECT qubit1, qubit2, value FROM pair_snapshots WHERE device_name = ? AND property_name = 'gate_error' "
            "AND vendor_measured_at <= ? AND id IN (SELECT MAX(id) FROM pair_snapshots WHERE device_name = ? "
            "AND property_name = 'gate_error' AND vendor_measured_at <= ? GROUP BY qubit1, qubit2)",
            (name, cutoff, name, cutoff)):
        errs.setdefault(int(q1), []).append(v)
        errs.setdefault(int(q2), []).append(v)
    for q, e in errs.items():
        vals.setdefault(q, {})["avg_gate_error"] = sum(e) / len(e)
    return vals


def _spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def check_chip_identity(device: str, compare_days_back: int = 7) -> dict:
    """Detect a silent hardware swap / qubit relabeling via per-qubit fingerprint correlation."""
    from datetime import timedelta
    name = _name(device)
    earliest = _q("SELECT MIN(vendor_measured_at) FROM qubit_snapshots WHERE device_name = ?", (name,))[0][0]
    if not earliest:
        return {"error": f"No per-qubit history for '{name}' yet.", "source": _SNAPSHOT_SRC}
    ref_date = (utcnow() - timedelta(days=compare_days_back)).isoformat()
    cur, ref = _fingerprint(name), _fingerprint(name, ref_date)
    if len(ref) < 5:
        return {"error": f"Not enough history {compare_days_back} days back to compare "
                         f"(only {len(ref)} qubits found). Earliest data: {earliest}.", "source": _SNAPSHOT_SRC}
    common = sorted(set(cur) & set(ref))
    per_property = {}
    for prop in ("t1", "t2", "readout_error", "avg_gate_error"):
        pairs = [(cur[q][prop], ref[q][prop]) for q in common if prop in cur.get(q, {}) and prop in ref.get(q, {})]
        if len(pairs) < 5:
            continue
        corr = _spearman([p[0] for p in pairs], [p[1] for p in pairs])
        if corr == corr:
            per_property[prop] = {"raw_correlation": round(corr, 4), "n_qubits": len(pairs)}
    if not per_property:
        return {"error": "No overlapping properties with enough data to compare.", "source": _SNAPSHOT_SRC}
    avg = sum(p["raw_correlation"] for p in per_property.values()) / len(per_property)
    threshold = 0.5
    return {"device": name, "compare_days_back": compare_days_back, "reference_earliest_available": earliest,
            "per_property": per_property, "avg_raw_correlation": round(avg, 4), "threshold_used": threshold,
            "verdict": "consistent" if avg >= threshold else "possible_hardware_change_or_insufficient_data",
            "source": _SNAPSHOT_SRC,
            "caveat": "Fixed provisional threshold (0.5 raw Spearman correlation), not an empirically "
                      "calibrated one. Treat a borderline result as inconclusive."}


def best_qubits(device: str, n: int = 5, *, source: str = "auto", max_age_hours: float = 6.0) -> dict:
    """Best ``n`` qubits by readout error + best two-qubit-gate error (lower is better).

    Needs per-qubit calibration, i.e. live (token) or snapshot data; there are no
    built-in per-qubit numbers, so this raises SourceUnavailable otherwise.
    """
    name = _name(device)
    cal = resolve_calibration(name, source, max_age_hours=max_age_hours)
    if cal is None or cal.provider != "ibm" or not cal.readout_error:
        from .sources import last_fallback_reason
        raise SourceUnavailable(f"per-qubit calibration for '{name}' is not available "
                                f"({last_fallback_reason(name) or 'no per-qubit data'}).")
    n = min(n, cal.num_qubits or len(cal.readout_error))
    best_cx: dict[int, float] = {}
    for (a, b), err in cal.pair_error.items():
        for q in (a, b):
            best_cx[q] = min(err, best_cx.get(q, 1.0))
    data = []
    for q in sorted(cal.readout_error):
        ro, cx = cal.readout_error.get(q), best_cx.get(q)
        t1, t2 = cal.t1_us.get(q), cal.t2_us.get(q)
        data.append({"qubit": q, "score": round((ro if ro is not None else 1.0) + (cx if cx is not None else 1.0), 6),
                     "readout_error": round(ro, 5) if ro is not None else None,
                     "best_cx_error": round(cx, 5) if cx is not None else None,
                     "t1_us": round(t1, 1) if t1 is not None else None,
                     "t2_us": round(t2, 1) if t2 is not None else None})
    data.sort(key=lambda d: d["score"])
    top = data[:n]
    idx = {d["qubit"] for d in top}
    links = [[a, b] for a, b in (cal.coupling_edges or []) if a in idx and b in idx]
    warn = None
    und = {(min(a, b), max(a, b)) for a, b in links}
    comp = {q: q for q in idx}

    def _root(x):
        while comp[x] != x:
            x = comp[x]
        return x
    for a, b in und:
        comp[_root(a)] = _root(b)
    connected = len({_root(q) for q in idx}) <= 1
    if cal.coupling_edges and not connected:
        warn = (f"WARNING: the top {n} qubits by score are NOT all connected on {name}'s coupling map. "
                f"Only {len(und)} direct link(s) between them. Use best_connected_qubits() to get the best group that IS connected.")
    return {"device": name, "n": n, "scoring": "readout_error + best_cx_error (lower = better)",
            "best_qubits": top, "connectivity": {"direct_links_between_top_qubits": links, "warning": warn},
            "calibration": cal.summary()}


#: A two-qubit gate error at or above this means the coupler is unusable (IBM reports 1.0 for dead couplers).
DEAD_COUPLER_ERROR = 0.5


def _group_cost(group, ro, edge_err):
    """(score, tree_links, all_links): readout of the qubits + a minimum spanning tree of the links inside the group
    (the n-1 links a circuit over the group needs). None if the group is not connected by links with known error."""
    inside = sorted((e, a, b) for (a, b), e in edge_err.items() if a in group and b in group)
    parent = {q: q for q in group}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    tree = []
    for e, a, b in inside:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            tree.append((e, a, b))
    if len(tree) != len(group) - 1:
        return None
    return sum(ro[q] for q in group) + sum(e for e, _, _ in tree), tree, inside


def best_connected_qubits(device: str, n: int = 5, *, source: str = "auto", max_age_hours: float = 6.0,
                          beam_width: int = 24) -> dict:
    """The best group of ``n`` qubits that is *connected* on the real coupling map.

    Score (lower is better) = sum of the group's readout errors + the two-qubit errors of the links the group needs
    (a minimum spanning tree of the links inside it, ``n - 1`` links). Found by beam search over connected groups, so
    it is the best group found, not a proof of the global optimum. Uses live data with keys, else the snapshot's
    pair data; raises :class:`SourceUnavailable` when there is no per-qubit/pair data (like :func:`best_qubits`).
    """
    name = _name(device)
    cal = resolve_calibration(name, source, max_age_hours=max_age_hours)
    if cal is None or cal.provider != "ibm" or not cal.readout_error or not cal.pair_error:
        from .sources import last_fallback_reason
        raise SourceUnavailable(f"per-qubit and coupling calibration for '{name}' is not available "
                                f"({last_fallback_reason(name) or 'no per-qubit data'}).")
    if n < 1:
        raise ValueError("n must be at least 1")
    ro = {q: e for q, e in cal.readout_error.items() if e is not None}
    edge_err: dict[tuple[int, int], float] = {}
    dead = set()
    for (a, b), e in cal.pair_error.items():
        if e >= DEAD_COUPLER_ERROR:       # unusable coupler: never searched, never in the spanning tree
            dead.add((min(a, b), max(a, b)))
            continue
        if a in ro and b in ro:
            k = (min(a, b), max(a, b))
            edge_err[k] = min(e, edge_err.get(k, 1.0))
    dead -= set(edge_err)                 # a link is dead only if no direction is usable
    nbrs: dict[int, set] = {}
    for a, b in edge_err:
        nbrs.setdefault(a, set()).add(b)
        nbrs.setdefault(b, set()).add(a)
    if n > 1 and not edge_err:
        raise SourceUnavailable(f"no usable two-qubit link data for '{name}'")
    if n > len(ro):
        raise ValueError(f"{name} has only {len(ro)} qubits with calibration data")
    beam = {frozenset([q]): (ro[q], [], []) for q in ro}
    beam = dict(sorted(beam.items(), key=lambda kv: kv[1][0])[:beam_width * 4])
    for _ in range(n - 1):
        nxt: dict = {}
        for grp in beam:
            for c in {x for q in grp for x in nbrs.get(q, ())} - grp:
                g2 = grp | {c}
                if g2 not in nxt:
                    cost = _group_cost(g2, ro, edge_err)
                    if cost:
                        nxt[g2] = cost
        if not nxt:
            raise SourceUnavailable(f"no connected group of {n} qubits found on '{name}'")
        beam = dict(sorted(nxt.items(), key=lambda kv: kv[1][0])[:beam_width])
    group, (score, tree, inside) = min(beam.items(), key=lambda kv: kv[1][0])
    return {"device": name, "n": n, "qubits": sorted(group),
            "links": [[a, b] for _, a, b in sorted((e, a, b) for e, a, b in tree)],
            "links_error": {f"{a}-{b}": round(e, 5) for e, a, b in tree},
            "all_links_inside_group": [[a, b] for _, a, b in inside],
            "readout_errors": {q: round(ro[q], 5) for q in sorted(group)},
            "score": round(score, 6),
            "dead_couplers_excluded": sorted([a, b] for a, b in dead),
            "scoring": "sum(readout_error) + two-qubit error of the n-1 links needed (lower = better); "
                       f"beam search (width {beam_width}), best group found",
            "calibration": cal.summary()}


def best_qubits_for_reproducibility(device: str, n: int = 5, min_history: int = 3, *,
                                    source: str = "auto", max_age_hours: float = 6.0) -> dict:
    """Like best_qubits, plus a penalty for qubits whose own T1 history is volatile."""
    name = _name(device)
    base = best_qubits(name, n=10_000, source=source, max_age_hours=max_age_hours)
    history: dict[int, list] = {}
    for qi, val in _q("SELECT qubit_index, value FROM qubit_snapshots WHERE device_name = ? AND property_name = 'T1' "
                      "ORDER BY qubit_index, vendor_measured_at", (name,)):
        history.setdefault(int(qi), []).append(val)
    scored = []
    for q in base["best_qubits"]:
        h = history.get(q["qubit"], [])
        if len(h) >= max(min_history, 2) and statistics.mean(h) > 0:  # stdev needs >= 2 points (the reference raises here when min_history=1)
            cv, low = statistics.stdev(h) / statistics.mean(h), False
        else:
            cv, low = None, True
        scored.append({**q, "t1_history_n": len(h),
                       "t1_coefficient_of_variation": round(cv, 4) if cv is not None else None,
                       "stability_adjusted_score": round(q["score"] + (cv or 0.0), 6), "low_confidence": low})
    scored.sort(key=lambda d: d["stability_adjusted_score"])
    return {"device": name, "n": n,
            "scoring": "readout_error + best_cx_error + T1 coefficient-of-variation (lower = better and more stable)",
            "best_qubits_for_reproducibility": scored[:n], "calibration": base["calibration"],
            "note": f"low_confidence=true means fewer than {min_history} historical T1 readings exist for "
                    "that qubit; its stability is unproven, not assumed good."}


def compare_devices(sort_by: str = "cx_error") -> dict:
    """Latest snapshot for every tracked IBM device, ranked."""
    rows = _q("SELECT name, num_qubits, operational, pending_jobs, avg_cx_error, avg_readout_error, median_t1_us, ts "
              "FROM device_snapshots WHERE id IN (SELECT MAX(id) FROM device_snapshots WHERE provider = 'ibm' "
              "AND avg_cx_error IS NOT NULL GROUP BY name)")
    cols = ["name", "num_qubits", "operational", "pending_jobs", "avg_cx_error", "avg_readout_error", "median_t1_us", "ts"]
    devs = [dict(zip(cols, r)) for r in rows]
    key = {"cx_error": "avg_cx_error", "readout_error": "avg_readout_error", "queue": "pending_jobs"}.get(sort_by, "avg_cx_error")
    devs.sort(key=lambda d: (d[key] is None, d[key]))
    return {"sorted_by": sort_by, "source": _SNAPSHOT_SRC, "devices": devs}


def queue_status() -> dict:
    """Pending-job counts from the latest snapshot of every tracked IBM device (shortest queue first)."""
    rows = _q("SELECT name, pending_jobs, operational, ts FROM device_snapshots WHERE id IN "
              "(SELECT MAX(id) FROM device_snapshots WHERE provider = 'ibm' AND pending_jobs IS NOT NULL GROUP BY name)")
    q = sorted(({"device": r[0], "pending_jobs": r[1], "operational": bool(r[2]), "as_of": r[3]} for r in rows),
               key=lambda d: d["pending_jobs"])
    return {"source": _SNAPSHOT_SRC, "queues": q}


def get_device_details(device: str, *, source: str = "auto", max_age_hours: float = 6.0) -> dict:
    """Per-device aggregate calibration (qubits, avg errors, T1/T2) from live or snapshot data, with provenance."""
    name = _name(device)
    cal = resolve_calibration(name, source, max_age_hours=max_age_hours)
    if cal is None:
        from .sources import last_fallback_reason
        raise SourceUnavailable(f"no calibration data for '{name}' ({last_fallback_reason(name) or 'none available'}).")

    def avg(d):
        v = list(d.values())
        return round(sum(v) / len(v), 5) if v else None

    out = {"name": name, "provider": cal.provider, "num_qubits": cal.num_qubits, "calibration": cal.summary()}
    if cal.provider == "ibm":
        out.update(avg_readout_error=avg(cal.readout_error), avg_cx_error=avg(cal.pair_error),
                   best_cx_error=round(min(cal.pair_error.values()), 5) if cal.pair_error else None,
                   worst_cx_error=round(max(cal.pair_error.values()), 5) if cal.pair_error else None,
                   avg_t1_us=round(avg(cal.t1_us), 1) if cal.t1_us else None,
                   avg_t2_us=round(avg(cal.t2_us), 1) if cal.t2_us else None)
    else:
        out.update(error_1q=cal.p1, error_2q=cal.p2, spam_error=cal.readout, status=cal.status)
    return out


def route_job(circuit, shots: int = 1024, max_minutes: float = 10.0, *, source: str = "auto",
              max_age_hours: float = 6.0) -> dict:
    """Recommend the IBM device with the lowest estimated cost that fits the circuit (ties: lowest cx error)."""
    from .circuits import as_circuit
    from .cost import estimate_runtime
    from .devices import resolve_device
    qc = as_circuit(circuit)
    names = [d["name"] for d in compare_devices()["devices"]]
    ranked, skipped = [], []
    for name in names:
        try:
            dev = resolve_device(name, source, max_age_hours=max_age_hours)
            if dev.calibration is None or dev.calibration.source == "builtin":
                raise SourceUnavailable(dev.provenance)
            if (dev.calibration.num_qubits or 0) < qc.num_qubits:
                skipped.append({"device": name, "reason": f"only {dev.calibration.num_qubits} qubits"})
                continue
            est = estimate_runtime(qc, dev, shots)
            if est["total_estimate_mins"] > max_minutes:
                skipped.append({"device": name, "reason": f"estimated {est['total_estimate_mins']} min exceeds budget"})
                continue
            errs = list(dev.calibration.pair_error.values())
            ranked.append({"device": name, "estimated_mins": est["total_estimate_mins"],
                           "queue_wait_mins": est["queue_wait_estimate_mins"], "circuit_depth": est["circuit_depth_after_transpile"],
                           "avg_cx_error": round(sum(errs) / len(errs), 5) if errs else None,
                           "calibration": dev.provenance})
        except Exception as e:
            skipped.append({"device": name, "reason": str(e)})
    ranked.sort(key=lambda r: (r["estimated_mins"], r["avg_cx_error"] or 1))
    if not ranked:
        return {"error": "No device fits your budget/qubit requirements or has usable data.", "skipped_devices": skipped}
    return {"recommendation": ranked[0]["device"], "ranked_devices": ranked, "skipped_devices": skipped,
            "circuit_requires_qubits": qc.num_qubits, "budget_max_minutes": max_minutes}


def audit_calibration_telemetry(device: str) -> dict:
    """Does the calibration *data* look like real measurements? (Not: is the device healthy.)

    Four checks on the shared history: (1) frozen values: a field identical across the last 5 readings although its
    last 20 show variance; (2) placeholder values: exactly 0, 0.5 or 1.0; (3) the physics invariant T2 <= 2*T1;
    (4) per-qubit copy-paste: almost all qubits reporting the same T1. Needs the snapshot database; raises
    :class:`HistoryUnavailable` offline.
    """
    name = _name(device)
    findings = []
    latest_ts = None
    for prop in ("avg_cx_error", "avg_readout_error", "median_t1_us", "median_t2_us"):
        rows = _q(f"SELECT ts, {prop} FROM device_snapshots WHERE name = ? AND {prop} IS NOT NULL "
                  "ORDER BY ts DESC LIMIT 20", (name,))
        if rows and (latest_ts is None or str(rows[0][0]) > latest_ts):
            latest_ts = str(rows[0][0])
        values = [v for _, v in rows]
        if len(values) >= 5:
            recent = values[:5]
            if len(set(recent)) == 1 and len(set(values)) > 1:
                findings.append({"check": "frozen_value", "property": prop,
                                 "message": f"{prop} has been exactly {recent[0]} for the last 5 real readings, but "
                                            f"this device's own longer history shows real variance "
                                            f"({len(set(values))} distinct values in last 20)."})
        for ts, v in rows[:5]:
            if v in (0.0, 0.5, 1.0):
                findings.append({"check": "suspicious_placeholder", "property": prop, "ts": ts,
                                 "message": f"{prop}={v} at {ts} — a suspiciously round number for a real physical "
                                            "measurement, worth checking against the vendor's raw record."})
    row = _q("SELECT ts, median_t1_us, median_t2_us FROM device_snapshots WHERE name = ? AND median_t1_us IS NOT NULL "
             "AND median_t2_us IS NOT NULL ORDER BY ts DESC LIMIT 1", (name,))
    if row:
        ts, t1, t2 = row[0]
        if t1 and t2 and t2 > 2 * t1:
            findings.append({"check": "physics_invariant_violation", "ts": ts,
                             "message": f"T2 ({t2}us) > 2*T1 ({2 * t1}us) at {ts} — not physically possible. "
                                        "This is feed corruption, never real physics."})
    newest = _q("SELECT MAX(vendor_measured_at) FROM qubit_snapshots WHERE device_name = ? AND property_name = 'T1'",
                (name,))[0][0]
    if newest:
        t1_vals = [v for (v,) in _q("SELECT value FROM qubit_snapshots WHERE device_name = ? AND property_name = 'T1' "
                                    "AND vendor_measured_at = ?", (name, newest))]
        if len(t1_vals) >= 10:
            distinct = len(set(t1_vals))
            if distinct <= max(1, len(t1_vals) // 10):
                findings.append({"check": "per_qubit_copy_paste", "ts": newest,
                                 "message": f"Only {distinct} distinct T1 value(s) across {len(t1_vals)} qubits at "
                                            f"{newest} — real chips have real per-qubit spread; this looks like an "
                                            "aggregation bug, not real uniformity."})
    age = None
    if latest_ts and (dt := parse_utc(latest_ts)):
        age = round((utcnow() - dt).total_seconds() / 3600, 2)
    return {"device": name, "source": _SNAPSHOT_SRC, "latest_reading_ts": latest_ts, "data_age_hours": age,
            "findings": findings, "n_findings": len(findings),
            "telemetry_trust_score": round(max(0.0, 1.0 - 0.25 * len(findings)), 2),
            "verdict": "trust" if not findings else "review_before_trusting",
            "note": "This audits whether the calibration DATA looks real, not whether the device is healthy — a device "
                    "can be genuinely unhealthy and still pass this audit, or be healthy with a broken feed."}
