import pytest
from qiskit import QuantumCircuit

import py_quantum_verifier as pqv
from py_quantum_verifier import checks_extra as ce


def test_significance_verified_fail_inconclusive():
    ok = ce.ground_truth_significance_test({"0": 2048, "1": 0}, ["0"], 2.0, 0.3)   # baseline 0.5, claim p=1.0
    assert ok["tost_verdict"] == "VERIFIED" and ok["one_sided"]
    bad = ce.ground_truth_significance_test({"00": 100, "01": 3996}, ["00"], 4.0, 0.2)
    assert bad["tost_verdict"] == "FAIL"
    few = ce.ground_truth_significance_test({"00": 5, "01": 5}, ["00"], 2.0, 0.2)
    assert few["tost_verdict"] == "INCONCLUSIVE" and few["shots_needed_to_resolve"] > 10


def test_binomial_tail_matches_known_values():
    from py_quantum_verifier.stats import binom_tail
    assert binom_tail(5, 10, 0.5, "less") == pytest.approx(0.623046875)
    assert binom_tail(5, 10, 0.5, "greater") == pytest.approx(0.623046875)
    assert binom_tail(0, 10, 0.5, "less") == pytest.approx(1 / 1024)


def test_required_shots_check():
    assert ce.required_shots_check(1, 4.0, 4, 100000)["passed"]
    bad = ce.required_shots_check(1, 1.5, 3, 10)
    assert not bad["passed"] and bad["required_shots"] > 10
    assert ce.required_shots_check(1, 1.0, 3, 10)["applicable"] is False


def test_holm_and_aggregate_and_double_correction_guard():
    assert ce.holm_bonferroni_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    with pytest.raises(ValueError):
        ce.holm_bonferroni_adjust([0.1, 0.2], family_size=1)
    r1 = {"ground_truth_significance_test": {"applicable": True, "p_value": 0.03}}
    r2 = {"ground_truth_significance_test": {"applicable": True, "p_value": 0.04}}
    agg = pqv.correct_for_multiple_comparisons([r1, r2, {}], family_size=4)
    assert agg["significant_before_correction"] == 2 and agg["significant_after_correction"] == 0
    with pytest.raises(ValueError, match="double"):
        ce.aggregate_significance([{"ground_truth_significance_test": {"holm_adjusted": True}}])


def test_reversed_bitstring_detection():
    r = ce.detect_reversed_bitstring_convention(["01"], {"10": 900, "01": 20, "00": 80})
    assert r["suspected_reversed_bit_order"]
    assert ce.detect_reversed_bitstring_convention(["01"], {"01": 900, "10": 20})["suspected_reversed_bit_order"] is False
    assert ce.detect_reversed_bitstring_convention(["0110"], {"0110": 5})["applicable"] is False


def test_register_mapping_and_stale_result():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 1)
    qc.measure(1, 0)
    m = ce.detect_suspicious_register_mapping(qc)
    assert not m["is_identity_mapping"] and "WRONG" in m["verdict"]
    both = QuantumCircuit(2, 1)
    both.measure(0, 0)
    both.measure(1, 0)
    assert ce.detect_suspicious_register_mapping(both)["multiple_qubits_share_a_clbit"]
    s = ce.detect_stale_job_result({"0": 90}, 100)
    assert not s["shot_count_matches"] and s["issues"]
    assert ce.detect_stale_job_result({"0": 100}, 100, "h", {"h": 5})["issues"]


def test_taxonomy():
    t = pqv.check_taxonomy()
    assert t["ground_truth_significance_test"]["kind"] == "statistical"
    assert {v["kind"] for v in t.values()} == {"structural", "heuristic", "statistical", "mundane_explanation"}


def test_verify_pipeline_reports_all_reference_checks():
    from tests.test_verify import bell
    v = pqv.verify_experiment(bell(), "ibm-heron", expected_marked_bitstrings=["00", "11"],
                              expected_amplification=2.0, tolerance=0.3)
    for k in ("semantic", "topology", "classical_reduction", "register_mapping", "shot_budget", "ideal_simulation",
              "noisy_simulation", "stale_result", "gate_synthesis", "fidelity_cross_check", "ground_truth",
              "ground_truth_significance_test", "reversed_bitstring"):
        assert k in v.checks, k
    assert v.checks["classical_reduction"]["method"] == "stabilizer_exact_deferral"
    assert v.checks["fidelity_cross_check"]["applicable"]


def test_gate_inflation_total_limit_is_20x():
    from py_quantum_verifier.checks import GATE_INFLATION_MAX_RATIO
    assert GATE_INFLATION_MAX_RATIO == 20.0
