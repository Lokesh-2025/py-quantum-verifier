"""Structural checks: semantics, topology, gate-synthesis inflation."""
from __future__ import annotations

import math
from collections import defaultdict

from qiskit import QuantumCircuit

from .circuits import as_circuit
from .devices import Device, get_device
from .native import ZZ_MAX_TURNS, compile_for_device

GATE_INFLATION_MAX_RATIO = 20.0   # raised from 8x on 2026-11-27 (correct IonQ cx circuits reach ~13x; the real rzz bug ~41x)
TUNABLE_2Q_MAX_RATIO = 1.5   # native 2q gate takes any angle -> expect ~1:1
FIXED_2Q_MAX_RATIO = 2.5     # cz/cx/ecr: arbitrary-angle rzz legitimately needs 2

_NON_GATES = {"measure", "barrier", "delay"}


def semantic_check(circuit: QuantumCircuit) -> dict:
    issues = []
    ops = circuit.count_ops()
    n_meas = ops.get("measure", 0)
    if not ops or all(k in _NON_GATES for k in ops):
        issues.append({"severity": "ERROR", "check": "empty_circuit",
                       "message": "Circuit has no quantum gates."})
    if n_meas == 0:
        issues.append({"severity": "ERROR", "check": "no_measurements",
                       "message": "Circuit has no measurements — you would get no results."})
    if circuit.num_clbits < n_meas:
        issues.append({"severity": "ERROR", "check": "classical_register_too_small",
                       "message": f"{n_meas} measurements but only {circuit.num_clbits} classical bits."})
    touched, entangled = set(), set()
    for inst in circuit.data:
        if inst.operation.name in _NON_GATES:
            continue
        idx = [circuit.find_bit(q).index for q in inst.qubits]
        touched.update(idx)
        if len(idx) >= 2:
            entangled.update(idx)
    lonely = sorted(touched - entangled)
    if lonely and circuit.num_qubits > 1:
        issues.append({"severity": "INFO", "check": "unentangled_qubits",
                       "message": f"Qubit(s) {lonely} never interact with other qubits."})
    return {"passed": not any(i["severity"] == "ERROR" for i in issues), "issues": issues}


def topology_check(circuit: QuantumCircuit, device: "str | Device") -> dict:
    dev = get_device(device)
    if dev.max_degree is None:
        return {"applicable": False, "passed": True,
                "note": f"{dev.name} is all-to-all connected — no routing/degree risk."}
    nbrs: dict[int, set] = defaultdict(set)
    for inst in circuit.data:
        if len(inst.qubits) == 2 and inst.operation.name not in _NON_GATES:
            a, b = (circuit.find_bit(q).index for q in inst.qubits)
            nbrs[a].add(b)
            nbrs[b].add(a)
    violations = [
        {"qubit": q, "degree": len(n), "estimated_extra_two_qubit_gates": (len(n) - dev.max_degree) * 3}
        for q, n in sorted(nbrs.items()) if len(n) > dev.max_degree
    ]
    return {
        "applicable": True, "passed": not violations, "max_degree": dev.max_degree,
        "violations": violations,
        "note": (f"All qubits within degree-{dev.max_degree} limit." if not violations else
                 f"{len(violations)} qubit(s) exceed degree {dev.max_degree}: routing will inject "
                 "SWAPs and can multiply the real two-qubit gate count."),
    }


def _physical_ops(circuit: QuantumCircuit, virtual_z: bool = False) -> dict:
    # Same convention as the reference tool: every gate counts except measure/barrier (rz included).
    return {k: v for k, v in circuit.count_ops().items() if k not in _NON_GATES}


def _n_2q(circuit: QuantumCircuit) -> int:
    return sum(1 for i in circuit.data
               if len(i.qubits) == 2 and i.operation.name not in _NON_GATES)


def _min_native_zz(inst) -> int:
    op = inst.operation
    if op.name == "rzz" and not op.is_parameterized():
        return max(1, math.ceil(abs(float(op.params[0])) / (2 * math.pi) / ZZ_MAX_TURNS))
    return 1


def gate_synthesis_check(circuit, device: "str | Device" = "ionq-forte-1", *,
                         transpiled: QuantumCircuit | None = None,
                         native_rzz_equivalence: bool = True) -> dict:
    """Catch silent transpiler gate blowups.

    Translates ``circuit`` onto ``device``'s native gateset and compares native
    gate counts with the logical ones. The canonical failure: a logical ``rzz``
    (one tunable interaction) that becomes 2 native ``zz`` plus a pile of
    single-qubit gates because the compiler has no *direct* ``rzz -> zz``
    equivalence and falls back to a generic ``cx`` decomposition.

    ``native_rzz_equivalence=False`` reproduces that unpatched-compiler
    behaviour so you can see (and test against) the failure. Pass ``transpiled``
    to audit a circuit your own toolchain produced instead.
    """
    circuit = as_circuit(circuit)
    dev = get_device(device)
    if transpiled is None:
        dev = dev.with_native_equivalences(native_rzz_equivalence)
        transpiled = compile_for_device(circuit, dev)

    logical = _physical_ops(circuit, virtual_z=False)
    native = _physical_ops(transpiled)
    l_total, n_total = sum(logical.values()), sum(native.values())
    total_ratio = n_total / l_total if l_total else 1.0
    l2, n2 = _n_2q(circuit), _n_2q(transpiled)
    if dev.target.two_qubit_native == "zz":
        # Native ZZ only spans |turns| <= 0.25, so a large-angle rzz legitimately
        # needs ceil(|turns|/0.25) native gates. That is the true minimum, not inflation.
        l2 = sum(_min_native_zz(i) for i in circuit.data
                 if len(i.qubits) == 2 and i.operation.name not in _NON_GATES)
    ratio_2q = n2 / l2 if l2 else 1.0
    limit_2q = FIXED_2Q_MAX_RATIO if dev.fixed_angle_two_qubit else TUNABLE_2Q_MAX_RATIO

    violations = []
    if total_ratio > GATE_INFLATION_MAX_RATIO:
        violations.append({
            "check": "total_gate_inflation", "ratio": round(total_ratio, 2),
            "message": f"Native gate count is {total_ratio:.1f}x the logical count "
                       f"(limit {GATE_INFLATION_MAX_RATIO}x) — likely a missing direct equivalence "
                       "to the native gateset, not real routing overhead."})
    if l2 and ratio_2q > limit_2q:
        violations.append({
            "check": "two_qubit_gate_inflation", "ratio": round(ratio_2q, 2),
            "message": f"{l2} logical two-qubit gate(s) became {n2} native two-qubit gate(s) "
                       f"({ratio_2q:.1f}x, limit {limit_2q}x for "
                       f"{'fixed-angle' if dev.fixed_angle_two_qubit else 'tunable'} native gates) — "
                       "likely a missing direct equivalence in the compiler."})
    return {
        "passed": not violations, "device": dev.name, "calibration": dev.provenance,
        "logical_gate_count": l_total, "native_gate_count": n_total,
        "inflation_ratio": round(total_ratio, 2),
        "logical_two_qubit_gates": l2, "native_two_qubit_gates": n2,
        "two_qubit_inflation_ratio": round(ratio_2q, 2), "two_qubit_limit": limit_2q,
        "native_ops": native, "violations": violations,
    }
