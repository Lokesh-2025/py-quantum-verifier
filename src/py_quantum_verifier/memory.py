"""Local prediction-vs-reality memory. A SQLite file *you* control; off by default; never uploaded.

Enable with ``memory.enable("path/to/file.db")`` (or set ``PQV_MEMORY_DB``). While disabled,
``record_*`` calls are no-ops and read functions report "memory disabled".
"""
from __future__ import annotations

from ._env import env

import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

_path: str | None = None
_NON_REAL_SOURCES = frozenset({"unit_test"})

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL, provider TEXT NOT NULL,
    target_device TEXT NOT NULL, circuit_hash TEXT NOT NULL, circuit_index_in_job INTEGER,
    marked_bitstrings TEXT, predicted_amplification REAL, source TEXT NOT NULL,
    real_job_id TEXT, real_amplification REAL, real_result_recorded_at TEXT);
CREATE TABLE IF NOT EXISTS shadow_mode_comparisons (
    id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL, provider TEXT NOT NULL,
    target_device TEXT NOT NULL, circuit_hash TEXT NOT NULL, source TEXT NOT NULL,
    total_shots INTEGER NOT NULL, marked_shots INTEGER NOT NULL, claimed_probability REAL NOT NULL,
    equivalence_margin_lower REAL NOT NULL, equivalence_margin_upper REAL NOT NULL, alpha REAL NOT NULL,
    ci_lower REAL NOT NULL, ci_upper REAL NOT NULL, ci_method TEXT NOT NULL, p_value REAL NOT NULL,
    tost_verdict TEXT NOT NULL, old_check_within_tolerance INTEGER NOT NULL,
    old_check_tolerance_used REAL, agree INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS tolerance_v2_comparisons (
    id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL, provider TEXT NOT NULL,
    target_device TEXT NOT NULL, circuit_hash TEXT NOT NULL, source TEXT NOT NULL,
    old_tolerance REAL NOT NULL, old_tolerance_source TEXT NOT NULL, old_within_tolerance INTEGER NOT NULL,
    new_tolerance REAL NOT NULL, new_statistical REAL NOT NULL, new_systematic REAL NOT NULL,
    new_systematic_source TEXT NOT NULL, new_within_tolerance INTEGER NOT NULL, agree INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS repro_experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_ts TEXT NOT NULL, provider TEXT NOT NULL, device_name TEXT NOT NULL,
    circuit_hash TEXT NOT NULL, n_runs INTEGER NOT NULL, shots INTEGER NOT NULL, status TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS repro_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, experiment_id INTEGER NOT NULL, run_index INTEGER NOT NULL,
    submitted_ts TEXT NOT NULL, job_id TEXT, status TEXT NOT NULL, counts TEXT, calibration_epoch TEXT);
"""


def enable(path: str | os.PathLike) -> str:
    """Turn memory on, storing everything in the SQLite file at ``path`` (created if missing)."""
    global _path
    _path = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(_path))
    os.makedirs(parent, exist_ok=True)
    with _connect():
        pass
    return _path


def disable() -> None:
    global _path
    _path = None


def db_path() -> str | None:
    return _path or env("PQV_MEMORY_DB") or None


def is_enabled() -> bool:
    return db_path() is not None


@contextmanager
def _connect():
    p = db_path()
    if p is None:
        raise RuntimeError("memory is disabled")
    conn = sqlite3.connect(p)
    try:
        conn.executescript(_SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def circuit_hash(qasm_string: str) -> str:
    return hashlib.sha256(qasm_string.encode()).hexdigest()[:16]


_OFF = {"recorded": False, "reason": "memory disabled (call memory.enable(path) to turn it on)"}


def record_prediction(qasm_string: str, provider: str, target_device: str,
                      predicted_amplification: float | None = None, marked_bitstrings: list | None = None,
                      source: str = "verify_experiment", circuit_index_in_job: int | None = None) -> dict:
    """Log a prediction at the moment it is made, before any real result exists."""
    if not is_enabled():
        return dict(_OFF)
    with _connect() as c:
        cur = c.execute(
            "INSERT INTO predictions (timestamp, provider, target_device, circuit_hash, circuit_index_in_job, "
            "marked_bitstrings, predicted_amplification, source) VALUES (?,?,?,?,?,?,?,?)",
            (_now(), provider, target_device, circuit_hash(qasm_string), circuit_index_in_job,
             json.dumps(marked_bitstrings) if marked_bitstrings else None, predicted_amplification, source))
        return {"prediction_id": cur.lastrowid, "recorded": True}


def attach_job_id(prediction_id: int, job_id: str) -> dict:
    if not is_enabled():
        return dict(_OFF)
    with _connect() as c:
        n = c.execute("UPDATE predictions SET real_job_id = ? WHERE id = ?", (job_id, prediction_id)).rowcount
    return {"prediction_id": prediction_id, "job_id": job_id, "linked": True} if n else {
        "error": f"no prediction found with id {prediction_id}"}


def record_real_result(prediction_id: int, real_amplification: float, real_job_id: str | None = None) -> dict:
    """Attach a real hardware result to a previously recorded prediction."""
    if not is_enabled():
        return dict(_OFF)
    with _connect() as c:
        n = c.execute("UPDATE predictions SET real_amplification = ?, real_job_id = COALESCE(?, real_job_id), "
                      "real_result_recorded_at = ? WHERE id = ?",
                      (real_amplification, real_job_id, _now(), prediction_id)).rowcount
    return {"prediction_id": prediction_id, "real_result_recorded": True} if n else {
        "error": f"no prediction found with id {prediction_id}"}


def find_predictions_for_job(job_id: str) -> list:
    if not is_enabled():
        return []
    with _connect() as c:
        rows = c.execute("SELECT id, circuit_index_in_job, marked_bitstrings, predicted_amplification "
                         "FROM predictions WHERE real_job_id = ? ORDER BY circuit_index_in_job", (job_id,)).fetchall()
    return [{"prediction_id": r[0], "circuit_index_in_job": r[1],
             "marked_bitstrings": json.loads(r[2]) if r[2] else None, "predicted_amplification": r[3]} for r in rows]


def _ph() -> str:
    return ",".join("?" for _ in _NON_REAL_SOURCES)


def memory_summary(provider: str | None = None) -> dict:
    """How far off have this tool's predictions been, per provider/device? Real recorded data only."""
    if not is_enabled():
        return {"memory_enabled": False, "total_predictions_ever_recorded": 0, "predictions_with_real_results": 0,
                "note": "memory is disabled; nothing has been recorded."}
    with _connect() as c:
        q = ("SELECT provider, target_device, predicted_amplification, real_amplification FROM predictions "
             f"WHERE real_amplification IS NOT NULL AND source NOT IN ({_ph()})")
        params = list(_NON_REAL_SOURCES)
        cq = f"SELECT COUNT(*) FROM predictions WHERE source NOT IN ({_ph()})"
        cparams = list(_NON_REAL_SOURCES)
        if provider:
            q += " AND provider = ?"; params.append(provider)
            cq += " AND provider = ?"; cparams.append(provider)
        rows = c.execute(q, params).fetchall()
        total = c.execute(cq, cparams).fetchone()[0]
    if not rows:
        return {"memory_enabled": True, "total_predictions_ever_recorded": total, "predictions_with_real_results": 0,
                "note": "No predictions have a real result attached yet. Call record_real_result once a real job "
                        "completes to start building trust data."}
    by: dict[str, list] = {}
    for prov, dev, pred, real in rows:
        by.setdefault(f"{prov}/{dev}", []).append((pred, real))
    breakdown = {}
    for key, pairs in by.items():
        errs = [abs(p - r) / r for p, r in pairs if r and p is not None]
        breakdown[key] = {"n": len(pairs), "mean_relative_error": round(sum(errs) / len(errs), 3) if errs else None,
                          "predictions_vs_real": [{"predicted": p, "real": r} for p, r in pairs]}
    return {"memory_enabled": True, "total_predictions_ever_recorded": total, "predictions_with_real_results": len(rows),
            "by_provider_device": breakdown,
            "note": "mean_relative_error is |predicted - real| / real, averaged; lower means more trustworthy so far. "
                    "Small samples should be read with caution."}


def verdict_track_record(tolerance: float = 0.5, provider: str | None = None) -> dict:
    """When this tool would have said GO, how often was the real result within ``tolerance``?"""
    if not is_enabled():
        return {"memory_enabled": False, "n": 0, "note": "memory is disabled; nothing has been recorded."}
    with _connect() as c:
        q = ("SELECT provider, target_device, predicted_amplification, real_amplification FROM predictions WHERE "
             "real_amplification IS NOT NULL AND predicted_amplification IS NOT NULL "
             f"AND source NOT IN ({_ph()})")
        params = list(_NON_REAL_SOURCES)
        if provider:
            q += " AND provider = ?"; params.append(provider)
        rows = c.execute(q, params).fetchall()
    if not rows:
        return {"memory_enabled": True, "n": 0,
                "note": "No predictions with both a predicted and real amplification recorded yet."}
    by: dict[str, list] = {}
    for prov, dev, pred, real in rows:
        by.setdefault(f"{prov}/{dev}", []).append((pred, real))
    breakdown, th, tn = {}, 0, 0
    for key, pairs in by.items():
        hits = sum(1 for p, r in pairs if p * (1 - tolerance) <= r <= p * (1 + tolerance))
        th, tn = th + hits, tn + len(pairs)
        breakdown[key] = {"n": len(pairs), "hits": hits, "hit_rate": round(hits / len(pairs), 3)}
    return {"memory_enabled": True, "tolerance_used": tolerance, "overall_n": tn,
            "overall_hit_rate": round(th / tn, 3), "by_provider_device": breakdown,
            "note": f"A 'hit' means the real result landed within {int(tolerance * 100)}% of the prediction, the "
                    "same logic that would have produced a GO at verification time."}


def record_shadow_mode_comparison(provider: str, target_device: str, qasm_string: str, old_check: dict,
                                  new_check: dict, old_check_tolerance: float | None = None,
                                  source: str = "verify_experiment") -> None:
    if not is_enabled() or not (old_check.get("applicable") and new_check.get("applicable")):
        return
    old_v, new_v = old_check["within_tolerance"], new_check["equivalent_at_alpha"]
    m, ci = new_check["equivalence_margin"], new_check["confidence_interval"]
    with _connect() as c:
        c.execute("INSERT INTO shadow_mode_comparisons (timestamp, provider, target_device, circuit_hash, source, "
                  "total_shots, marked_shots, claimed_probability, equivalence_margin_lower, equivalence_margin_upper, "
                  "alpha, ci_lower, ci_upper, ci_method, p_value, tost_verdict, old_check_within_tolerance, "
                  "old_check_tolerance_used, agree) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (_now(), provider, target_device, circuit_hash(qasm_string), source, new_check["total_shots"],
                   new_check["marked_shots"], new_check["claimed_probability"], m["lower"], m["upper"],
                   new_check["alpha"], ci["lower"], ci["upper"], ci["method"], new_check["p_value"],
                   new_check["tost_verdict"], int(old_v), old_check_tolerance, int(old_v == new_v)))


def record_tolerance_v2_comparison(provider: str, target_device: str, qasm_string: str, old_check: dict,
                                   old_tolerance: float, old_tolerance_source: str, new_estimate: dict,
                                   source: str = "verify_experiment") -> None:
    if not is_enabled() or not (old_check.get("applicable") and new_estimate.get("applicable")):
        return
    exp, obs = old_check["expected_amplification"], old_check["observed_amplification"]
    nt = new_estimate["tolerance"]
    new_within = exp * (1 - nt) <= obs <= exp * (1 + nt)
    old_within = old_check["within_tolerance"]
    with _connect() as c:
        c.execute("INSERT INTO tolerance_v2_comparisons (timestamp, provider, target_device, circuit_hash, source, "
                  "old_tolerance, old_tolerance_source, old_within_tolerance, new_tolerance, new_statistical, "
                  "new_systematic, new_systematic_source, new_within_tolerance, agree) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (_now(), provider, target_device, circuit_hash(qasm_string), source, old_tolerance,
                   old_tolerance_source, int(old_within), nt, new_estimate["statistical"], new_estimate["systematic"],
                   new_estimate["systematic_source"], int(new_within), int(old_within == new_within)))


def _disagreements(table: str, limit: int) -> dict:
    if not is_enabled():
        return {"memory_enabled": False, "total_comparisons_logged": 0, "disagreement_count": 0, "disagreements": [],
                "note": "memory is disabled; nothing has been recorded."}
    with _connect() as c:
        c.row_factory = sqlite3.Row
        total = c.execute(f"SELECT COUNT(*) FROM {table} WHERE source NOT IN ({_ph()})", list(_NON_REAL_SOURCES)).fetchone()[0]
        rows = [dict(r) for r in c.execute(
            f"SELECT * FROM {table} WHERE agree = 0 AND source NOT IN ({_ph()}) ORDER BY id DESC LIMIT ?",
            list(_NON_REAL_SOURCES) + [limit]).fetchall()]
    return {"memory_enabled": True, "total_comparisons_logged": total, "disagreement_count": len(rows),
            "disagreements": rows,
            "note": ("No comparisons logged yet." if total == 0 else
                     f"{len(rows)} of {total} logged comparisons disagreed (showing up to {limit} most recent). "
                     "Read these after real experiments accumulate before trusting either check on its own.")}


def shadow_mode_disagreement_log(limit: int = 50) -> dict:
    return _disagreements("shadow_mode_comparisons", limit)


def tolerance_v2_disagreement_log(limit: int = 50) -> dict:
    return _disagreements("tolerance_v2_comparisons", limit)


# ------------------------------------------------------------------ reproducibility experiments
def create_repro_experiment(provider: str, device: str, circuit_qasm: str, n_runs: int, shots: int) -> int | None:
    """Store a new repeat-run experiment; returns its id, or None when memory is disabled."""
    if not is_enabled():
        return None
    with _connect() as c:
        return c.execute("INSERT INTO repro_experiments (created_ts, provider, device_name, circuit_hash, n_runs, shots, "
                         "status) VALUES (?,?,?,?,?,?, 'running')",
                         (_now(), provider, device, circuit_hash(circuit_qasm), n_runs, shots)).lastrowid


def add_repro_run(experiment_id: int, run_index: int, job_id: str, calibration_epoch: str | None) -> None:
    if not is_enabled() or experiment_id is None:
        return
    with _connect() as c:
        c.execute("INSERT INTO repro_runs (experiment_id, run_index, submitted_ts, job_id, status, calibration_epoch) "
                  "VALUES (?,?,?,?, 'submitted', ?)", (experiment_id, run_index, _now(), job_id, calibration_epoch))


def get_repro_experiment(experiment_id: int) -> dict | None:
    if not is_enabled():
        return None
    with _connect() as c:
        exp = c.execute("SELECT provider, device_name, n_runs, shots, status FROM repro_experiments WHERE id = ?",
                        (experiment_id,)).fetchone()
        if not exp:
            return None
        runs = c.execute("SELECT run_index, job_id, counts, calibration_epoch FROM repro_runs WHERE experiment_id = ? "
                         "ORDER BY run_index", (experiment_id,)).fetchall()
    return {"provider": exp[0], "device": exp[1], "n_runs": exp[2], "shots": exp[3], "status": exp[4],
            "runs": [{"run_index": r[0], "job_id": r[1], "counts": json.loads(r[2]) if r[2] else None,
                      "calibration_epoch": r[3]} for r in runs]}


def save_repro_counts(experiment_id: int, run_index: int, counts: dict) -> None:
    if not is_enabled():
        return
    with _connect() as c:
        c.execute("UPDATE repro_runs SET status='done', counts=? WHERE experiment_id=? AND run_index=?",
                  (json.dumps(counts), experiment_id, run_index))


def finish_repro_experiment(experiment_id: int) -> None:
    if not is_enabled():
        return
    with _connect() as c:
        c.execute("UPDATE repro_experiments SET status='complete' WHERE id=?", (experiment_id,))
