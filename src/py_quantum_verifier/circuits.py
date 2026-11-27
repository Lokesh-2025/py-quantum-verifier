from __future__ import annotations

from qiskit import QuantumCircuit

CircuitLike = "QuantumCircuit | str"


def as_circuit(circuit) -> QuantumCircuit:
    """Accept a QuantumCircuit, an OpenQASM 2 string or an OpenQASM 3 string."""
    if isinstance(circuit, QuantumCircuit):
        return circuit
    if isinstance(circuit, str):
        if "OPENQASM 3" in circuit[:200]:
            from qiskit import qasm3
            return qasm3.loads(circuit)
        return QuantumCircuit.from_qasm_str(circuit)
    raise TypeError(f"Expected QuantumCircuit or OpenQASM string, got {type(circuit).__name__}")


def normalize_counts(counts: dict) -> dict:
    """Strip register separators ('01 1' -> '011')."""
    out: dict[str, int] = {}
    for k, v in counts.items():
        k = k.replace(" ", "")
        out[k] = out.get(k, 0) + int(v)
    return out
