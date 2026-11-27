"""diff_compilers: Qiskit vs TKET on the same circuit, each checked for correctness."""
from __future__ import annotations

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator

from . import _optional
from .circuits import as_circuit
from .devices import Device, get_device
from .native import to_native

MAX_QUBITS_FOR_EXACT_CHECK = 12
TKET_HINT = 'TKET not installed: pip install "py-quantum-verifier[tket]"'


def _two_q(qc: QuantumCircuit) -> int:
    return sum(1 for i in qc.data if len(i.qubits) == 2)


def _stats(qc: QuantumCircuit) -> dict:
    return {"depth": qc.depth(), "two_qubit_gates": _two_q(qc), "total_gates": qc.size()}


def _compile_tket(circuit: QuantumCircuit, dev: Device) -> QuantumCircuit:
    from pytket import OpType
    from pytket.extensions.qiskit import qiskit_to_tk, tk_to_qiskit
    from pytket.passes import AutoRebase, FullPeepholeOptimise, SequencePass
    two_q = {"cz": OpType.CZ, "cx": OpType.CX, "ecr": OpType.ECR}[dev.target.two_qubit_native]
    gateset = {two_q, OpType.Rz, OpType.SX, OpType.X}
    tkc = qiskit_to_tk(circuit)
    SequencePass([FullPeepholeOptimise(), AutoRebase(gateset)]).apply(tkc)
    return tk_to_qiskit(tkc)


def diff_compilers(circuit, device: "str | Device" = "ibm-heron") -> dict:
    """Compile with Qiskit and (if installed) TKET onto ``device``'s native basis.

    Each output is verified against the original by exact unitary equivalence
    (up to 12 qubits) before it is allowed to win; the recommendation is the
    verified result with the fewest two-qubit gates. Without TKET installed the
    Qiskit result is still returned, with ``tket.available == False``.
    """
    qc = as_circuit(circuit)
    dev = get_device(device)
    unitary = qc.remove_final_measurements(inplace=False) if any(
        i.operation.name == "measure" for i in qc.data) else qc
    can_verify = unitary.num_qubits <= MAX_QUBITS_FOR_EXACT_CHECK
    ref = Operator(unitary) if can_verify else None

    def run(name, fn) -> dict:
        try:
            out = fn()
        except Exception as e:
            return {"available": True, "error": str(e)}
        r = {"available": True, **_stats(out)}
        r["verified"] = bool(Operator(out).equiv(ref)) if can_verify else None
        return r

    if dev.target.two_qubit_native == "zz":
        qiskit_fn = lambda: to_native(unitary, dev.target)  # noqa: E731
    else:
        qiskit_fn = lambda: transpile(unitary, basis_gates=list(dev.target.basis_gates),  # noqa: E731
                                      optimization_level=1, seed_transpiler=0)
    results = {"qiskit": run("qiskit", qiskit_fn)}

    if dev.target.two_qubit_native == "zz":
        results["tket"] = {"available": False, "note": "TKET comparison supports fixed-angle (cz/cx/ecr) devices only."}
    elif not _optional.HAS_TKET:
        results["tket"] = {"available": False, "note": TKET_HINT}
    else:
        results["tket"] = run("tket", lambda: _compile_tket(unitary, dev))

    ok = {k: v for k, v in results.items() if v.get("verified") is True}
    if ok:
        win = min(ok, key=lambda k: ok[k]["two_qubit_gates"])
        rec = f"{win}: verified, {ok[win]['two_qubit_gates']} two-qubit gates."
    else:
        rec = ("No compiler output could be verified" +
               ("" if can_verify else f" ({unitary.num_qubits} qubits > {MAX_QUBITS_FOR_EXACT_CHECK}, exact check skipped)")
               + " — review manually before submitting.")
    return {"device": dev.name, "results": results, "recommendation": rec}
