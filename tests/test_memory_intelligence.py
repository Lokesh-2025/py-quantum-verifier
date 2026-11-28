import pytest

import py_quantum_verifier as pqv
from py_quantum_verifier import memory
from tests.test_verify import bell


def test_memory_is_off_by_default_and_noops():
    assert not memory.is_enabled()
    assert memory.record_prediction("q", "ibm", "d", 1.0)["recorded"] is False
    assert memory.memory_summary()["memory_enabled"] is False
    assert pqv.recommend_tolerance("ibm", "d")["recommended_tolerance"] == 0.5


def test_enable_creates_only_the_chosen_file(tmp_path):
    p = tmp_path / "mem.db"
    memory.enable(p)
    assert p.exists() and memory.is_enabled()
    r = memory.record_prediction("OPENQASM", "ionq", "qpu.forte-1", 10.0, ["00"])
    assert r["recorded"] and memory.attach_job_id(r["prediction_id"], "job1")["linked"]
    assert memory.find_predictions_for_job("job1")[0]["predicted_amplification"] == 10.0
    assert memory.record_real_result(r["prediction_id"], 8.0)["real_result_recorded"]
    s = memory.memory_summary("ionq")
    assert s["by_provider_device"]["ionq/qpu.forte-1"]["mean_relative_error"] == 0.25
    assert memory.record_real_result(999, 1.0)["error"]


def _seed(n, predicted=10.0, real=9.0, source="ionq_submit_job"):
    for _ in range(n):
        r = memory.record_prediction("q", "ionq", "qpu.forte-1", predicted, ["00"], source=source)
        memory.record_real_result(r["prediction_id"], real)


def test_recommend_tolerance_needs_three_points(tmp_path):
    memory.enable(tmp_path / "m.db")
    _seed(2)
    assert pqv.recommend_tolerance("ionq", "qpu.forte-1")["confidence"].startswith("default")
    _seed(1)
    rec = pqv.recommend_tolerance("ionq", "qpu.forte-1")
    assert rec["n_real_data_points"] == 3
    assert rec["recommended_tolerance"] == pytest.approx(min(1.0, (1 / 9) * 1.5 + 0.1), abs=1e-3)


def test_unit_test_sources_are_excluded(tmp_path):
    memory.enable(tmp_path / "m.db")
    _seed(5, source="unit_test")
    assert pqv.recommend_tolerance("ionq", "qpu.forte-1")["n_real_data_points"] == 0
    assert memory.verdict_track_record()["n"] == 0


def test_verdict_track_record(tmp_path):
    memory.enable(tmp_path / "m.db")
    _seed(3, 10.0, 9.0)
    _seed(1, 10.0, 2.0)
    t = memory.verdict_track_record(tolerance=0.5)
    assert t["overall_n"] == 4 and t["overall_hit_rate"] == 0.75


def test_verify_uses_recommended_tolerance_and_reports_it(tmp_path):
    memory.enable(tmp_path / "m.db")
    v0 = pqv.verify_experiment(bell(), "ionq-forte-1")
    assert v0.metrics["tolerance_used"] == 0.5 and "default" in v0.metrics["tolerance_source"]
    # seed history for the preset name used by verify
    for _ in range(3):
        r = memory.record_prediction("q", "ionq", "ionq-forte-1", 10.0, ["00"], source="x")
        memory.record_real_result(r["prediction_id"], 9.0)
    v = pqv.verify_experiment(bell(), "ionq-forte-1")
    assert v.metrics["tolerance_source"].startswith("recommended")
    assert pqv.verify_experiment(bell(), "ionq-forte-1", tolerance=0.3).metrics["tolerance_source"] == "explicit"


def test_verify_with_claim_writes_shadow_logs(tmp_path):
    memory.enable(tmp_path / "m.db")
    v = pqv.verify_experiment(bell(), "ionq-forte-1", expected_marked_bitstrings=["00", "11"],
                              expected_amplification=2.0, tolerance=0.2)
    assert v.go
    assert pqv.shadow_mode_disagreement_log()["total_comparisons_logged"] == 1
    assert pqv.tolerance_v2_disagreement_log()["total_comparisons_logged"] == 1
    assert "tolerance_breakdown" in v.checks["ground_truth"]


def test_estimate_tolerance_band_decomposes():
    counts = {"00": 2000, "11": 2000, "01": 48, "10": 48}
    b = pqv.estimate_tolerance_band("ionq", "d", {"counts": counts}, ["00", "11"], default=0.5)
    assert b["applicable"] and b["systematic"] == 0.5 and b["systematic_source"].startswith("default")
    assert b["tolerance"] == pytest.approx((b["statistical"] ** 2 + 0.25) ** 0.5, abs=1e-3)
    assert pqv.estimate_tolerance_band("ionq", "d", {}, ["00"])["applicable"] is False


def test_estimate_tolerance_band_blends_history(tmp_path):
    memory.enable(tmp_path / "m.db")
    _seed(6)  # mean error ~ 1/9, n=6 -> credibility 0.5
    b = pqv.estimate_tolerance_band("ionq", "qpu.forte-1", {"counts": {"00": 1000, "11": 1000}}, ["00", "11"], default=0.5)
    hist = min(1.0, (1 / 9) * 1.5 + 0.1)
    assert b["systematic"] == pytest.approx(0.5 * hist + 0.5 * 0.5, abs=1e-3)
    assert "credibility=0.5" in b["systematic_source"]
