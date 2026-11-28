"""Repro experiments, telemetry audit and IonQ device list. Everything is mocked: nothing reaches real hardware."""
from types import SimpleNamespace as NS

import pytest
from qiskit import QuantumCircuit

import py_quantum_verifier as pqv
from py_quantum_verifier import HistoryUnavailable, SourceUnavailable, memory
from tests.conftest import iso
from tests.test_cost_jobs import FakeIBMService, FakeIonQProvider, resp
from tests.test_verify import bell


class Sampler:
    runs: list = []

    def __init__(self, mode):
        pass

    def run(self, pubs, shots):
        Sampler.runs.append(shots)
        return NS(job_id=lambda n=len(Sampler.runs): f"job-{n}")


class Service(FakeIBMService):
    """Finished jobs return the counts registered in ``results``; others report RUNNING."""
    def __init__(self, results=None, **kw):
        super().__init__(**kw)
        self.results = results or {}

    def job(self, jid):
        if jid not in self.results:
            return NS(status=lambda: "RUNNING", backend=lambda: "ibm_fez")
        bits = NS(get_counts=lambda: self.results[jid])
        return NS(status=lambda: "DONE", backend=lambda: "ibm_fez", result=lambda: [NS(data=NS(meas=bits))])


@pytest.fixture(autouse=True)
def _reset():
    Sampler.runs.clear()


# ------------------------------------------------------------------ repro
def test_repro_is_gated_like_submit_job():
    blocked = QuantumCircuit(2)
    blocked.h(0)                                               # no measurements -> verifier BLOCK
    r = pqv.start_repro_experiment(blocked, "ibm_fez", 3, confirm_real_hardware=True, service=Service(), sampler_cls=Sampler)
    assert r["started"] is False and "Refused by the verifier" in r["error"] and Sampler.runs == []
    r = pqv.start_repro_experiment(bell(), "ibm_fez", 3, service=Service(), sampler_cls=Sampler)   # no confirmation
    assert r["started"] is False and "confirm_real_hardware" in r["hint"] and Sampler.runs == []


def test_repro_budget_is_checked_for_all_runs():
    # one run fits in the quota, five do not
    one = pqv.start_repro_experiment(bell(), "ibm_fez", 2, 1024, confirm_real_hardware=True,
                                     service=Service(remaining=10_000), sampler_cls=Sampler)
    assert one["started"] and len(one["job_ids"]) == 2
    Sampler.runs.clear()
    r = pqv.start_repro_experiment(bell(), "ibm_fez", 5, 1024, confirm_real_hardware=True,
                                   service=Service(remaining=0), sampler_cls=Sampler)
    assert r["started"] is False and "quota" in r["error"] and Sampler.runs == []


def test_repro_start_and_score_with_memory(tmp_path):
    memory.enable(tmp_path / "m.db")
    r = pqv.start_repro_experiment(bell(), "ibm_fez", 3, 800, confirm_real_hardware=True,
                                   service=Service(), sampler_cls=Sampler)
    assert r["started"] and r["experiment_id"] == 1 and r["job_ids"] == ["job-1", "job-2", "job-3"]
    assert Sampler.runs == [800, 800, 800]
    pending = pqv.repro_score(1, service=Service({"job-1": {"00": 500, "11": 500}}))
    assert pending["status"] == "incomplete" and pending["pending_runs"] == [1, 2]
    same = {"00": 500, "11": 500}
    out = pqv.repro_score(1, service=Service({j: same for j in r["job_ids"]}))
    assert out["reproducibility_score"] == 1.0 and out["verdict"] == "RELIABLE" and out["n_runs"] == 3
    assert out["calibration_drifted_between_runs"] is False
    # counts were stored: scoring again needs no service
    assert pqv.repro_score(1, service=Service())["reproducibility_score"] == 1.0


def test_repro_unreliable_and_stateless_job_ids():
    svc = Service({"a": {"00": 1000}, "b": {"11": 1000}, "c": {"01": 1000}})
    out = pqv.repro_score(job_ids=["a", "b", "c"], provider="ibm", service=svc)
    assert out["verdict"] == "UNRELIABLE" and out["reproducibility_score"] < 0.7


def test_repro_without_memory_says_so_and_experiment_id_needs_memory():
    r = pqv.start_repro_experiment(bell(), "ibm_fez", 2, confirm_real_hardware=True, service=Service(), sampler_cls=Sampler)
    assert r["started"] and r["experiment_id"] is None and any("memory is off" in n for n in r["notes"])
    with pytest.raises(ValueError, match="memory"):
        pqv.repro_score(1)
    with pytest.raises(ValueError):
        pqv.repro_score()


def test_repro_on_free_ionq_simulator_needs_no_confirmation():
    r = pqv.start_repro_experiment(bell(), "simulator", 2, ionq_provider=FakeIonQProvider())
    assert r["started"] and r["is_real_hardware"] is False and len(r["job_ids"]) == 2


# ------------------------------------------------------------------ telemetry audit
def test_audit_clean_feed_is_trusted(fake_db):
    a = pqv.audit_calibration_telemetry("ibm_fez")
    assert a["verdict"] == "trust" and a["findings"] == [] and a["telemetry_trust_score"] == 1.0
    assert a["data_age_hours"] is not None and "snapshot database" in a["source"]


def _add_device_row(db, ts, **kw):
    cols = [r[1] for r in db.execute("PRAGMA table_info(device_snapshots)")]
    row = {c: None for c in cols}
    row.update(ts=iso(ts), provider="ibm", name="ibm_fez", num_qubits=7, operational=1, **kw)
    db.execute(f"INSERT INTO device_snapshots ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", list(row.values()))


def test_audit_flags_frozen_placeholder_and_physics_violation(fake_db):
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone.utc)
    for i in range(5):    # five identical newest readings, impossible T2, round-number placeholder
        _add_device_row(fake_db, now + timedelta(minutes=i + 1), median_t1_us=50.0, median_t2_us=120.0,
                        avg_cx_error=0.5, avg_readout_error=0.02)
    a = pqv.audit_calibration_telemetry("ibm_fez")
    kinds = {f["check"] for f in a["findings"]}
    assert {"frozen_value", "suspicious_placeholder", "physics_invariant_violation"} <= kinds
    assert a["verdict"] == "review_before_trusting" and a["telemetry_trust_score"] < 1.0


def test_audit_flags_per_qubit_copy_paste(fake_db):
    for q in range(12):
        fake_db.execute("INSERT INTO qubit_snapshots (device_name, qubit_index, property_name, value, unit, "
                        "vendor_measured_at, polled_at) VALUES ('ibm_fez', ?, 'T1', 99.0, 'us', '2099-01-01T00:00:00+00:00', "
                        "'2099-01-01T00:00:00+00:00')", (q,))
    assert "per_qubit_copy_paste" in {f["check"] for f in pqv.audit_calibration_telemetry("ibm_fez")["findings"]}


def test_audit_offline_raises_not_invents():
    with pytest.raises(HistoryUnavailable):
        pqv.audit_calibration_telemetry("ibm_fez")
    with pytest.raises(ValueError):
        pqv.audit_calibration_telemetry("ibm-heron")


# ------------------------------------------------------------------ IonQ devices
BACKENDS = [{"backend": "qpu.forte-1", "status": "available", "qubits": 36, "average_queue_time": 5,
             "characterization_url": "/characterizations/c1", "location": "us"},
            {"backend": "qpu.forte-enterprise-1", "status": "available", "qubits": 36, "average_queue_time": 9,
             "characterization_url": "/characterizations/c2"},
            {"backend": "simulator", "status": "available", "qubits": 29},
            {"backend": "qpu.aria-1", "status": "unavailable", "qubits": 25, "characterization_url": "/c3"}]
CHARS = {"/characterizations/c1": {"fidelity": {"2q": {"mean": 0.995}, "1q": {"mean": 0.9998}, "spam": {"mean": 0.996}}},
         "/characterizations/c2": {"fidelity": {"2q": {"mean": 0.998}, "1q": {"mean": 0.9999}, "spam": {"mean": 0.997}}}}


def http_get(url, headers):
    assert headers["Authorization"] == "apiKey k"
    path = url.replace("https://api.ionq.co/v0.3", "")
    return resp(BACKENDS if path == "/backends" else CHARS[path]) if path in ("/backends", *CHARS) else resp({})


def test_ionq_devices_live(monkeypatch):
    monkeypatch.setenv("IONQ_API_KEY", "k")
    out = pqv.ionq_devices(http_get=http_get)
    assert out["source"] == "live" and out["data_age_hours"] == 0.0
    by = {d["name"]: d for d in out["devices"]}
    assert by["simulator"]["type"] == "simulator" and by["qpu.forte-1"]["num_qubits"] == 36
    assert by["qpu.aria-1"]["available"] is False


def test_ionq_compare_live_ranks_by_fidelity(monkeypatch):
    monkeypatch.setenv("IONQ_API_KEY", "k")
    out = pqv.ionq_compare_devices(http_get=http_get)
    assert [d["name"] for d in out["devices"]] == ["qpu.forte-enterprise-1", "qpu.forte-1"]
    assert out["devices"][0]["rank_by_two_qubit_fidelity"] == 1


def test_ionq_devices_snapshot_fallback_and_explicit_live_raises(fake_db):
    out = pqv.ionq_devices()
    assert out["source"] == "snapshot" and out["devices"][0]["name"] == "qpu.forte-1" and out["data_age_hours"] < 1
    with pytest.raises(SourceUnavailable):
        pqv.ionq_devices(source="live")
    assert pqv.ionq_compare_devices(source="snapshot")["devices"][0]["two_qubit_fidelity_mean"] == 0.995


def test_ionq_devices_nothing_available_raises():
    with pytest.raises(SourceUnavailable, match="No IonQ device data"):
        pqv.ionq_devices()


def test_ionq_devices_stale_snapshot_rejected(monkeypatch):
    from tests.conftest import build_fake_db
    from py_quantum_verifier import turso
    db = build_fake_db(polled_hours_ago=9)
    monkeypatch.setattr(turso, "execute", lambda sql, params=(), timeout=0: [tuple(r) for r in db.execute(sql, tuple(params)).fetchall()])
    with pytest.raises(SourceUnavailable, match="9.0h old"):
        pqv.ionq_devices(source="snapshot")
    assert pqv.ionq_devices(source="snapshot", max_age_hours=12)["source"] == "snapshot"


def test_find_optimal_backend_includes_ionq_ranking(monkeypatch):
    from py_quantum_verifier import sources
    monkeypatch.setenv("IONQ_API_KEY", "k")
    monkeypatch.setattr(sources, "_live_ionq", lambda name: (_ for _ in ()).throw(RuntimeError("mock: no live")))
    r = pqv.find_optimal_backend(bell(), ibm_device="ibm-heron", ionq_device="qpu.forte-1", http_get=http_get)
    assert r["ionq_device_ranking"]["source"] == "live"
    assert r["ionq"]["rank_among_ionq_devices"] == 2 and r["ionq"]["n_ionq_devices_compared"] == 2
    assert "ranks 2 of 2" in r["recommendation"]


def test_find_optimal_backend_survives_missing_ionq_ranking():
    r = pqv.find_optimal_backend(bell(), ibm_device="ibm-heron", ionq_device="ionq-forte-1")
    assert "error" in r["ionq_device_ranking"] and "side by side" in r["recommendation"]
