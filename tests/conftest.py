"""Shared fixtures. By default NO test may touch the network or read real credentials."""
import os
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from py_quantum_verifier import memory, sources, turso


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    for k in ("IBM_QUANTUM_TOKEN", "IONQ_API_KEY", "PQV_MEMORY_DB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PQV_NO_DOTENV", "1")   # tests never read a developer's real .env
    memory.disable()
    sources.clear_cache()

    def _no_net(*a, **k):
        raise turso.RemoteUnavailable("network disabled in tests")

    if not os.environ.get("PQV_RUN_NETWORK"):
        import requests

        def _no_http(*a, **k):
            raise AssertionError("a test tried to use the network (requests); mock it")

        monkeypatch.setattr(requests.sessions.Session, "request", _no_http)
    monkeypatch.setattr(turso, "execute", _no_net)
    monkeypatch.setattr(turso, "columns", _no_net)
    yield
    memory.disable()
    sources.clear_cache()


def iso(dt):
    return dt.isoformat()


_DEVICE_COLS = ["id", "ts", "provider", "name", "num_qubits", "operational", "pending_jobs", "avg_cx_error",
                "avg_readout_error", "median_t1_us", "median_t2_us", "native_gate_set", "coupling_map_edges",
                "connectivity_density", "qubit_yield_fraction", "max_shots", "day_of_week", "hour_utc",
                "processor_family", "backend_version", "online_date", "last_calibration_dt", "dt_ns",
                "avg_2q_gate_duration_ns", "avg_readout_length_ns", "avg_prob_meas0_prep1", "avg_prob_meas1_prep0",
                "rep_delay_default_ms", "clops_h", "max_experiments", "quantum_volume"]


def build_fake_db(polled_hours_ago: float = 0.5, n: int = 7) -> sqlite3.Connection:
    """A 7-qubit line 'ibm_fez' plus an IonQ device, shaped like the real public database."""
    now = datetime.now(timezone.utc)
    polled = now - timedelta(hours=polled_hours_ago)
    db = sqlite3.connect(":memory:", check_same_thread=False)
    db.execute(f"CREATE TABLE device_snapshots ({', '.join(c + (' INTEGER PRIMARY KEY' if c == 'id' else '') for c in _DEVICE_COLS)})")
    db.execute("CREATE TABLE qubit_snapshots (id INTEGER PRIMARY KEY, device_name, qubit_index, property_name, value, unit, vendor_measured_at, polled_at)")
    db.execute("CREATE TABLE pair_snapshots (id INTEGER PRIMARY KEY, device_name, qubit1, qubit2, gate_name, property_name, value, unit, vendor_measured_at, polled_at)")
    db.execute("CREATE TABLE gate1q_snapshots (id INTEGER PRIMARY KEY, device_name, qubit_index, gate_name, property_name, value, unit, vendor_measured_at, polled_at)")
    db.execute("CREATE TABLE ionq_extras (id INTEGER PRIMARY KEY, ts, name, status, degraded, avg_queue_time, fidelity_1q_mean, fidelity_1q_median, fidelity_2q_median, fidelity_spam_median, time_readout_s, time_reset_s, time_1q_s, time_2q_s, characterization_date, last_updated)")

    def dev_row(ts, **kw):
        row = {c: None for c in _DEVICE_COLS}
        base = dict(ts=iso(ts), provider="ibm", name="ibm_fez", num_qubits=n, operational=1, pending_jobs=4,
                    avg_cx_error=0.008, avg_readout_error=0.02, median_t1_us=150.0, median_t2_us=100.0,
                    last_calibration_dt=iso(now - timedelta(hours=3)))
        base.update(kw)
        row.update(base)
        db.execute(f"INSERT INTO device_snapshots ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", list(row.values()))

    for h in (30, 24, 18, 12, 6, 1):  # history, for alerts / profile
        dev_row(now - timedelta(hours=h))
    # a later calibration with a T1 drop and cx spike -> alerts
    dev_row(now - timedelta(minutes=10), median_t1_us=90.0, avg_cx_error=0.0125)
    measured = iso(now - timedelta(hours=3))
    for q in range(n):
        for prop, val in (("T1", 100.0 + 10 * q), ("T2", 80.0 + 5 * q), ("readout_error", 0.01 + 0.002 * q),
                          ("prob_meas1_prep0", 0.006 + 0.001 * q), ("prob_meas0_prep1", 0.014 + 0.003 * q)):
            db.execute("INSERT INTO qubit_snapshots (device_name, qubit_index, property_name, value, unit, vendor_measured_at, polled_at) VALUES (?,?,?,?,?,?,?)",
                       ("ibm_fez", q, prop, val, "us", measured, iso(polled)))
        for gate in ("sx", "x"):
            db.execute("INSERT INTO gate1q_snapshots (device_name, qubit_index, gate_name, property_name, value, unit, vendor_measured_at, polled_at) VALUES (?,?,?,?,?,?,?,?)",
                       ("ibm_fez", q, gate, "gate_error", 0.0003 + 0.0001 * q, "", measured, iso(polled)))
            db.execute("INSERT INTO gate1q_snapshots (device_name, qubit_index, gate_name, property_name, value, unit, vendor_measured_at, polled_at) VALUES (?,?,?,?,?,?,?,?)",
                       ("ibm_fez", q, gate, "gate_length", 3.2e-8, "s", measured, iso(polled)))
    for a in range(n - 1):
        for (x, y) in ((a, a + 1), (a + 1, a)):
            db.execute("INSERT INTO pair_snapshots (device_name, qubit1, qubit2, gate_name, property_name, value, unit, vendor_measured_at, polled_at) VALUES (?,?,?,?,?,?,?,?,?)",
                       ("ibm_fez", x, y, "cz", "gate_error", 0.004 + 0.001 * a, "", measured, iso(polled)))
            db.execute("INSERT INTO pair_snapshots (device_name, qubit1, qubit2, gate_name, property_name, value, unit, vendor_measured_at, polled_at) VALUES (?,?,?,?,?,?,?,?,?)",
                       ("ibm_fez", x, y, "cz", "gate_length", 6.8e-8, "s", measured, iso(polled)))
    db.execute("INSERT INTO ionq_extras (ts, name, status, degraded, avg_queue_time, fidelity_1q_mean, fidelity_2q_median, fidelity_spam_median, characterization_date) VALUES (?,?,?,?,?,?,?,?,?)",
               (iso(polled), "qpu.forte-1", "available", 0, 0.0, 0.9999, 0.995, 0.996, str(int((now - timedelta(days=2)).timestamp()))))
    db.commit()
    return db


@pytest.fixture
def fake_db(monkeypatch):
    """Route the (otherwise disabled) history database to an in-memory sqlite with real-shaped tables."""
    db = build_fake_db()

    def execute(sql, params=(), timeout=0):
        return [tuple(r) for r in db.execute(sql, tuple(params)).fetchall()]

    def columns(table):
        return [r[1] for r in db.execute(f"PRAGMA table_info({table})").fetchall()]

    monkeypatch.setattr(turso, "execute", execute)
    monkeypatch.setattr(turso, "columns", columns)
    return db
