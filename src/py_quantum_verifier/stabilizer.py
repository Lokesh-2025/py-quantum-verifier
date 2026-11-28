"""Clifford/stabilizer exact verification (Gottesman-Knill) and the classical-reduction pre-check."""
from __future__ import annotations

from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, StabilizerState

MAX_OUTCOMES_IN_REPORT = 64


def _unitary_only(circuit: QuantumCircuit) -> QuantumCircuit:
    out = circuit.remove_final_measurements(inplace=False)
    out.data = [i for i in out.data if i.operation.name not in ("measure", "barrier")]
    return out


def is_clifford_circuit(circuit: QuantumCircuit) -> dict:
    try:
        Clifford(_unitary_only(circuit))
        return {"is_clifford": True, "reason": None}
    except Exception as e:
        return {"is_clifford": False, "reason": str(e)}


def verify_stabilizer_circuit(circuit: QuantumCircuit) -> dict:
    """Exact measurement distribution of a Clifford-only circuit via the stabilizer tableau (any qubit count)."""
    chk = is_clifford_circuit(circuit)
    if not chk["is_clifford"]:
        return {"applicable": False, "reason": "circuit contains a non-Clifford gate, not verifiable via the "
                                              f"stabilizer formalism: {chk['reason']}"}
    probs = StabilizerState(Clifford(_unitary_only(circuit))).probabilities_dict()
    return {"applicable": True, "n_qubits": circuit.num_qubits,
            "exact_probabilities": {k: round(v, 6) for k, v in probs.items()}, "support_size": len(probs),
            "method": "stabilizer tableau (Gottesman-Knill) — exact, polynomial-time regardless of qubit count"}


def verify_stabilizer_hardware_result(circuit: QuantumCircuit, hw_counts: dict) -> dict:
    """Check counts against the exact stabilizer prediction: any impossible outcome is pure noise."""
    pred = verify_stabilizer_circuit(circuit)
    if not pred["applicable"]:
        return pred
    if not hw_counts:
        return {"applicable": False, "reason": "No hardware counts provided."}
    valid = {b for b, p in pred["exact_probabilities"].items() if p > 0}
    total = sum(hw_counts.values())
    vs = sum(c for b, c in hw_counts.items() if b in valid)
    lb = vs / total if total else 0
    bad = sorted(((b, c) for b, c in hw_counts.items() if b not in valid), key=lambda kv: -kv[1])[:5]
    return {"applicable": True, "n_qubits": pred["n_qubits"], "support_size": pred["support_size"],
            "fidelity_lower_bound": round(lb, 4), "valid_shots": vs, "total_shots": total,
            "top_invalid_bitstrings": bad,
            "verdict": f"Fidelity lower bound {round(lb, 3)} ({vs}/{total} shots landed on one of the "
                       f"{pred['support_size']} outcomes possible under the exact stabilizer prediction)."}


def classical_reduction_check(circuit: QuantumCircuit) -> dict:
    """Is the circuit exactly classically resolvable? Clifford -> stabilizer path; else optional CUDA-Q cross-check."""
    chk = is_clifford_circuit(circuit)
    if chk["is_clifford"]:
        res = verify_stabilizer_circuit(circuit)
        probs = res.get("exact_probabilities", {})
        if len(probs) > MAX_OUTCOMES_IN_REPORT:
            top = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:MAX_OUTCOMES_IN_REPORT]
            res = {**res, "exact_probabilities": dict(top), "exact_probabilities_truncated": True,
                   "exact_probabilities_shown": MAX_OUTCOMES_IN_REPORT}
        return {"applicable": True, "method": "stabilizer_exact_deferral", "classically_resolvable": True,
                "stabilizer_result": res,
                "note": "Clifford circuit — exactly solved in polynomial time by the stabilizer tableau."}
    from . import _optional
    if not _optional.HAS_CUDAQ:
        return {"applicable": False,
                "note": 'non-Clifford circuit; cudaq is not installed so the exact-statevector cross-check was '
                        'skipped (pip install "py-quantum-verifier[cuda]").'}
    return _cudaq_crosscheck(circuit)


def _cudaq_crosscheck(circuit: QuantumCircuit) -> dict:  # pragma: no cover - needs cudaq
    from qiskit.quantum_info import Statevector, entropy, partial_trace
    try:
        import cudaq
        from qiskit import qasm2
        kernel_sv = _cudaq_statevector(circuit, cudaq, qasm2)
    except Exception as e:
        return {"applicable": True, "method": "cudaq_exact_statevector", "classically_resolvable": None,
                "error": f"cudaq exact simulation failed on this target: {e}"}
    aer_sv = Statevector.from_instruction(circuit.remove_final_measurements(inplace=False))
    keys = set(kernel_sv.probabilities_dict()) | set(aer_sv.probabilities_dict())
    pa, pb = kernel_sv.probabilities_dict(), aer_sv.probabilities_dict()
    tvd = 0.5 * sum(abs(pa.get(k, 0) - pb.get(k, 0)) for k in keys)
    n = circuit.num_qubits
    ent = float(entropy(partial_trace(kernel_sv, list(range(n // 2, n))))) if n // 2 else 0.0
    return {"applicable": True, "method": "cudaq_exact_statevector", "classically_resolvable": True,
            "cross_check_vs_aer_exact_statevector": {"total_variation_distance": round(tvd, 8),
                                                     "significant_disagreement": bool(tvd > 0.01)},
            "entanglement_entropy_half_bipartition": round(ent, 4), "low_entanglement": bool(ent < 0.05)}


def _cudaq_statevector(circuit, cudaq, qasm2):  # pragma: no cover
    """Translate a (small) Qiskit circuit into a CUDA-Q kernel and read the exact state."""
    import numpy as np
    from qiskit.quantum_info import Statevector
    kernel = cudaq.make_kernel()
    q = kernel.qalloc(circuit.num_qubits)
    ops = {"h": kernel.h, "x": kernel.x, "y": kernel.y, "z": kernel.z, "s": kernel.s, "t": kernel.t,
           "sdg": kernel.sdg, "tdg": kernel.tdg}
    for inst in circuit.remove_final_measurements(inplace=False).data:
        name, idx = inst.operation.name, [circuit.find_bit(b).index for b in inst.qubits]
        p = [float(x) for x in inst.operation.params]
        if name in ops:
            ops[name](q[idx[0]])
        elif name in ("rx", "ry", "rz"):
            getattr(kernel, name)(p[0], q[idx[0]])
        elif name == "cx":
            kernel.cx(q[idx[0]], q[idx[1]])
        elif name == "cz":
            kernel.cz(q[idx[0]], q[idx[1]])
        elif name == "swap":
            kernel.swap(q[idx[0]], q[idx[1]])
        elif name == "barrier":
            continue
        else:
            raise ValueError(f"gate '{name}' is not translated to CUDA-Q in this release")
    amps = np.array(cudaq.get_state(kernel))
    # CUDA-Q is big-endian in qubit order, Qiskit little-endian: reorder.
    n = circuit.num_qubits
    perm = [int(format(i, f"0{n}b")[::-1], 2) for i in range(2 ** n)]
    return Statevector(amps[perm])
