import pytest

import py_quantum_verifier as pqv
from py_quantum_verifier import HistoryUnavailable, SourceUnavailable


def test_history_needs_internet_and_says_so():
    with pytest.raises(HistoryUnavailable, match="no offline fallback"):
        pqv.device_history("ibm_fez")


def test_history_rejects_non_real_names():
    with pytest.raises(ValueError):
        pqv.device_history("ibm-heron")


def test_device_history_profile_on_date(fake_db):
    h = pqv.device_history("ibm_fez", days=3)
    assert len(h["snapshots"]) == 7 and h["snapshots"][0]["ts"] < h["snapshots"][-1]["ts"]
    p = pqv.device_profile("ibm_fez")
    assert p["name"] == "ibm_fez" and p["num_qubits"] == 7 and "source" in p
    day = h["snapshots"][-1]["ts"][:10]
    d = pqv.device_on_date("ibm_fez", day)
    assert d["found"] and d["snapshots_that_day"] >= 1
    assert pqv.device_on_date("ibm_fez", "2001-01-01")["found"] is False


def test_alerts_detect_t1_drop_and_cx_spike(fake_db):
    a = pqv.get_alerts("ibm_fez", days=3)
    kinds = {x["type"] for x in a["alerts"]}
    assert {"t1_drop", "cx_error_spike"} <= kinds
    assert pqv.get_alerts("ibm_fez", days=3)["total"] == len(a["alerts"])


def test_best_qubits_ranks_by_readout_plus_gate_error(fake_db):
    r = pqv.best_qubits("ibm_fez", n=3, max_age_hours=24)
    assert r["calibration"]["source"] == "snapshot"
    assert [q["qubit"] for q in r["best_qubits"]][0] == 0          # lowest readout + cx error
    assert r["connectivity"]["warning"] is None                    # 0,1,2 are linked on the line
    far = pqv.best_qubits("ibm_fez", n=7)
    assert len(far["best_qubits"]) == 7


def test_best_qubits_without_data_raises():
    with pytest.raises(SourceUnavailable):
        pqv.best_qubits("ibm_fez")


def test_best_qubits_for_reproducibility_flags_low_confidence(fake_db):
    r = pqv.best_qubits_for_reproducibility("ibm_fez", n=3, min_history=3)
    assert all(q["low_confidence"] for q in r["best_qubits_for_reproducibility"])  # only one T1 reading each
    for q in range(7):  # a second T1 reading per qubit, earlier in time
        fake_db.execute("INSERT INTO qubit_snapshots (device_name, qubit_index, property_name, value, unit, vendor_measured_at, polled_at) "
                        "VALUES ('ibm_fez', ?, 'T1', ?, 'us', '2026-01-01 00:00:00+00:00', '2026-01-01T00:00:00+00:00')", (q, 90.0 + q))
    r2 = pqv.best_qubits_for_reproducibility("ibm_fez", n=3, min_history=2)
    rows = r2["best_qubits_for_reproducibility"]
    assert not any(q["low_confidence"] for q in rows) and all(q["t1_coefficient_of_variation"] > 0 for q in rows)


def test_chip_identity_insufficient_history_is_reported(fake_db):
    r = pqv.check_chip_identity("ibm_fez", compare_days_back=7)
    assert "error" in r  # all fake readings are 3h old; nothing existed 7 days ago


def test_compare_devices(fake_db):
    r = pqv.compare_devices()
    assert r["devices"][0]["name"] == "ibm_fez"


def test_queue_status_and_device_details(fake_db):
    assert pqv.queue_status()["queues"][0]["device"] == "ibm_fez"
    d = pqv.get_device_details("ibm_fez")
    assert d["num_qubits"] == 7 and d["calibration"]["source"] == "snapshot" and d["avg_cx_error"] > 0


def test_route_job_picks_a_fitting_device(fake_db):
    from tests.test_verify import bell
    r = pqv.route_job(bell(), max_minutes=60, max_age_hours=24)
    assert r["recommendation"] == "ibm_fez" and "snapshot" in r["ranked_devices"][0]["calibration"]
    from qiskit import QuantumCircuit
    big = QuantumCircuit(20, 20)
    big.h(range(20))
    big.measure(range(20), range(20))
    assert "error" in pqv.route_job(big, max_age_hours=24)
