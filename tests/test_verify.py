import sys

import pytest
from qiskit import QuantumCircuit

import py_quantum_verifier as pqv
from py_quantum_verifier import (
    analyze_circuit_gradients, diff_compilers, falsify_claim, find_robust_circuit,
    gate_synthesis_check, verify_experiment,
)


def bell(measure=True) -> QuantumCircuit:
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    if measure:
        qc.measure([0, 1], [0, 1])
    return qc


def rzz_circuit(theta=0.7) -> QuantumCircuit:
    qc = QuantumCircuit(2, 2)
    qc.h([0, 1])
    qc.rzz(theta, 0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


# ---- verify_experiment -------------------------------------------------
def test_clean_circuit_is_go():
    v = pqv.verify_experiment(bell(), "ionq-forte-1")
    assert v.status == "GO" and v.go, v
    assert v.checks["gate_synthesis"]["native_two_qubit_gates"] == 1
    assert v.metrics["two_qubit_inflation_ratio"] == 1.0


def test_clean_circuit_with_known_answer_is_go():
    # Bell state: P(00)+P(11) ~= 1 against a 0.5 uniform baseline -> 2x amplification.
    v = verify_experiment(bell(), "ionq-forte-1", expected_marked_bitstrings=["00", "11"],
                          expected_amplification=2.0, tolerance=0.2)
    assert v.status == "GO", v


def test_accepts_qasm_string():
    qasm = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[2];\nh q[0];\ncx q[0],q[1];\nmeasure q -> c;\n"
    assert verify_experiment(qasm, "ionq-forte-1").status == "GO"


def test_silent_rzz_blowup_is_blocked():
    """Compiler without a direct rzz -> native ZZ equivalence emits 2 zz + extra 1q gates."""
    dev = pqv.get_device("ionq-forte-1").with_native_equivalences(direct_rzz=False)
    v = verify_experiment(rzz_circuit(), dev)
    assert v.status == "BLOCK" and v.blocked
    gsc = v.checks["gate_synthesis"]
    assert gsc["logical_two_qubit_gates"] == 1 and gsc["native_two_qubit_gates"] == 2
    assert "two_qubit_gate_inflation" in {x["check"] for x in gsc["violations"]}
    assert "Gate-synthesis" in v.reason


def test_rzz_with_direct_equivalence_is_go():
    v = verify_experiment(rzz_circuit(), "ionq-forte-1")
    assert v.status == "GO"
    assert v.checks["gate_synthesis"]["native_two_qubit_gates"] == 1


def test_gate_synthesis_check_standalone():
    bad = gate_synthesis_check(rzz_circuit(), "ionq-forte-1", native_rzz_equivalence=False)
    good = gate_synthesis_check(rzz_circuit(), "ionq-forte-1")
    assert not bad["passed"] and good["passed"]
    assert bad["native_two_qubit_gates"] == 2 * good["native_two_qubit_gates"]


def test_rzz_on_fixed_angle_device_is_not_a_false_alarm():
    # 2 cz per arbitrary-angle rzz is the true minimum on cz-native hardware.
    assert gate_synthesis_check(rzz_circuit(), "ibm-heron")["passed"]


def test_semantic_failure_blocks():
    qc = QuantumCircuit(2)
    qc.h(0)
    v = verify_experiment(qc)
    assert v.blocked and "measurements" in v.reason


def test_topology_violation_blocks_on_heavy_hex():
    qc = QuantumCircuit(5, 5)
    for t in range(1, 5):
        qc.cx(0, t)  # degree 4 > 3
    qc.measure(range(5), range(5))
    v = verify_experiment(qc, "ibm-heron")
    assert v.blocked and "Topology" in v.reason
    assert verify_experiment(qc, "ionq-forte-1").checks["topology"]["applicable"] is False


def test_false_claim_is_blocked_by_ground_truth():
    v = verify_experiment(bell(), "ionq-forte-1", expected_marked_bitstrings=["00", "11"],
                          expected_amplification=3.5, tolerance=0.1)
    assert v.blocked


def test_underpowered_shots_blocked():
    v = verify_experiment(bell(), "ionq-forte-1", shots=10,
                          expected_marked_bitstrings=["00"], expected_amplification=1.5)
    assert v.blocked and "shots" in v.reason


def test_offline_no_credentials_needed(monkeypatch):
    for k in ("IBM_QUANTUM_TOKEN", "IONQ_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert verify_experiment(bell(), "ibm-heron").go


# ---- falsify_claim -----------------------------------------------------
def test_falsify_confirms_real_entanglement():
    r = falsify_claim(bell(), "ionq-forte-1", ["00", "11"])
    assert r.supported and r.verdict == "SUPPORTED"
    assert r.isolated_effect > 0.4 and r.real_signal > 0.95 and 0.4 < r.control_signal < 0.6


def test_falsify_rejects_noise_artifact():
    """CX with a |0> control does nothing: '99% Bell-like' counts are a product state."""
    qc = QuantumCircuit(2, 2)
    qc.cx(0, 1)  # forgot the H
    qc.measure([0, 1], [0, 1])
    r = falsify_claim(qc, "ibm-heron", ["00", "11"])  # noisy device: readout error 1.5%
    assert r.real_signal > 0.9          # looks great...
    assert not r.supported              # ...but the entanglement-free control matches it
    assert abs(r.isolated_effect) < 0.05


def test_falsify_discovery_mode():
    assert falsify_claim(bell(), "ionq-forte-1").supported
    qc = QuantumCircuit(2, 2)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    assert not falsify_claim(qc, "ionq-forte-1").supported


def test_falsify_requires_entangling_gates():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    with pytest.raises(ValueError):
        falsify_claim(qc)


# ---- find_robust_circuit ----------------------------------------------
def test_find_robust_circuit_prefers_shallow_candidate_under_noise():
    shallow = bell()
    deep = QuantumCircuit(2, 2)
    deep.h(0)
    for _ in range(15):  # logically a no-op, but costs real two-qubit error on hardware
        deep.cx(0, 1)
        deep.barrier()  # barriers stop the optimizer from cancelling the pair
        deep.cx(0, 1)
        deep.barrier()
    deep.cx(0, 1)
    deep.measure([0, 1], [0, 1])
    noisy = pqv.get_device("ibm-heron").with_noise(p2=2e-2)
    res = find_robust_circuit([deep, shallow], noisy, ["00", "11"], shots=2048)
    assert res["winner_index"] == 1
    assert len(res["candidates"]) == 2


# ---- diff_compilers ----------------------------------------------------
def test_diff_compilers_qiskit_verified():
    r = diff_compilers(bell(), "ibm-heron")
    assert r["results"]["qiskit"]["verified"] is True
    assert "qiskit" in r["recommendation"] or "tket" in r["recommendation"]
    if not pqv.optional_features()["tket"]:
        assert r["results"]["tket"]["available"] is False
        assert "pip install" in r["results"]["tket"]["note"]


# ---- gradients ---------------------------------------------------------
def test_gradients_missing_pennylane_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "pennylane", None)  # makes `import pennylane` raise ImportError
    with pytest.raises(ImportError, match=r"py-quantum-verifier\[pennylane\]"):
        analyze_circuit_gradients(lambda p, wires: None, [0.1], 1)


def test_gradients_with_pennylane():
    qml = pytest.importorskip("pennylane")

    def ansatz(p, wires):
        qml.RX(p[0], wires=0)
        qml.RY(p[1], wires=0)

    r = analyze_circuit_gradients(ansatz, [0.4, 0.2], 1)
    assert r["n_params"] == 2 and not r["barren_plateau_risk"]
    flat = analyze_circuit_gradients(ansatz, [0.0, 0.0], 1)  # <Z>=1 is a stationary point
    assert flat["barren_plateau_risk"]


def test_large_angle_rzz_is_not_flagged_as_inflation():
    # |2.5 rad| > a quarter turn: native ZZ legitimately needs 2 chunks.
    assert gate_synthesis_check(rzz_circuit(2.5), "ionq-forte-1")["passed"]


def qaoa_ring(n: int, gamma=0.8, beta=0.4) -> QuantumCircuit:
    qc = QuantumCircuit(n, n)
    qc.h(range(n))
    for i in range(n):
        qc.rzz(gamma, i, (i + 1) % n)
    qc.rx(2 * beta, range(n))
    qc.measure(range(n), range(n))
    return qc
