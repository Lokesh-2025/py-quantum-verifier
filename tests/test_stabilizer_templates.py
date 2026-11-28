import pytest
from qiskit import QuantumCircuit

import py_quantum_verifier as pqv


def ghz(n):
    return pqv.ghz_parity_check_circuit(n)


def test_stabilizer_exact_at_100_qubits():
    r = pqv.verify_stabilizer_circuit(ghz(100))
    assert r["applicable"] and r["support_size"] == 2 and set(r["exact_probabilities"].values()) == {0.5}


def test_non_clifford_is_not_applicable():
    qc = QuantumCircuit(1, 1)
    qc.rx(0.3, 0)
    qc.measure(0, 0)
    assert pqv.verify_stabilizer_circuit(qc)["applicable"] is False
    assert pqv.is_clifford_circuit(qc)["is_clifford"] is False


def test_stabilizer_hardware_result():
    r = pqv.verify_stabilizer_hardware_result(ghz(3), {"000": 480, "111": 500, "010": 20})
    assert r["fidelity_lower_bound"] == pytest.approx(0.98) and r["top_invalid_bitstrings"] == [("010", 20)]
    assert pqv.verify_stabilizer_hardware_result(ghz(3), {})["applicable"] is False


def test_classical_reduction_caps_report():
    qc = QuantumCircuit(8, 8)
    qc.h(range(8))
    qc.measure(range(8), range(8))
    r = pqv.classical_reduction_check(qc)
    assert r["stabilizer_result"]["exact_probabilities_truncated"] and len(r["stabilizer_result"]["exact_probabilities"]) == 64


def test_ghz_template_one_call():
    r = pqv.run_ghz_parity_check(4, "ionq-forte-1")
    assert r["applicable"] and r["fidelity_lower_bound"] > 0.95
    assert pqv.verify_ghz_parity({})["applicable"] is False


def test_graph_coloring_template():
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    r = pqv.run_graph_coloring_search(edges, 4, "ibm-heron", shots=2048)
    assert r["applicable"] and r["any_valid_coloring_found"]
    with pytest.raises(ValueError):
        pqv.graph_coloring_oracle_circuit([(0, 9)], 4)
    assert not pqv.verify_graph_coloring({"0000": 10}, edges)["any_valid_coloring_found"]
