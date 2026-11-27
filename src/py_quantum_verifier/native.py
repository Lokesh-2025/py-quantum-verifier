"""Offline model of a native gateset and the transpile path onto it.

The silent-blowup class of bug lives here: if the transpiler has no *direct*
equivalence from a logical gate (e.g. ``rzz``) to the target's native gate
(e.g. IonQ's tunable ``zz``), it falls back to a generic decomposition and
emits several native two-qubit gates where one suffices. We model both paths
so the blowup is reproducible and detectable without any vendor SDK/token.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate, Parameter
from qiskit.circuit.equivalence import EquivalenceLibrary
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
from qiskit.circuit.library import CXGate, CZGate, RZZGate
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import (
    BasisTranslator,
    Optimize1qGatesDecomposition,
    RemoveBarriers,
)
from qiskit.transpiler.passes.optimization import CommutativeCancellation


class ZZGate(Gate):
    """Tunable native ZZ interaction, angle in *turns* (IonQ convention).

    ``ZZ(t) == RZZ(2*pi*t)``. Valid hardware range is ``|t| <= 0.25``.
    """

    def __init__(self, turns, label=None):
        super().__init__("zz", 2, [turns], label=label)

    def _define(self):
        qc = QuantumCircuit(2, name="zz")
        qc.rzz(2 * math.pi * self.params[0], 0, 1)
        self.definition = qc

    def __array__(self, dtype=complex, copy=None):
        t = float(self.params[0])
        phase = np.exp(-1j * math.pi * t)
        return np.diag([phase, phase.conjugate(), phase.conjugate(), phase]).astype(dtype)


ZZ_MAX_TURNS = 0.25


@dataclass(frozen=True)
class NativeTarget:
    name: str
    basis_gates: tuple[str, ...]
    two_qubit_native: str
    fixed_angle_two_qubit: bool
    #: Register the direct rzz -> native-ZZ equivalence (the correct behaviour).
    direct_rzz: bool = True


def _equivalence_library(target: NativeTarget) -> EquivalenceLibrary:
    lib = EquivalenceLibrary(base=SessionEquivalenceLibrary)
    if target.two_qubit_native == "zz":
        theta = Parameter("theta")
        if target.direct_rzz:
            qc = QuantumCircuit(2)
            qc.append(ZZGate(theta / (2 * math.pi)), [0, 1])
            lib.add_equivalence(RZZGate(theta), qc)
        # CZ = (S x S) . ZZ(-1/4) up to global phase  (exp(-i*pi/4 ZZ))
        cz = QuantumCircuit(2)
        cz.append(ZZGate(-0.25), [0, 1])
        cz.rz(math.pi / 2, 0)
        cz.rz(math.pi / 2, 1)
        lib.add_equivalence(CZGate(), cz)
        cx = QuantumCircuit(2)
        cx.h(1)
        cx.cz(0, 1)
        cx.h(1)
        lib.add_equivalence(CXGate(), cx)
    return lib


def _split_large_zz(circuit: QuantumCircuit) -> QuantumCircuit:
    """Exact split of rzz beyond the native ZZ range into commuting chunks."""
    out = circuit.copy_empty_like()
    for inst in circuit.data:
        if inst.operation.name == "rzz" and not inst.operation.is_parameterized():
            theta = float(inst.operation.params[0])
            n = max(1, math.ceil(abs(theta / (2 * math.pi)) / ZZ_MAX_TURNS))
            for _ in range(n):
                out.rzz(theta / n, *inst.qubits)
        else:
            out.append(inst.operation, inst.qubits, inst.clbits)
    return out


def to_native(circuit: QuantumCircuit, target: NativeTarget) -> QuantumCircuit:
    """Translate ``circuit`` to ``target``'s native basis (no routing)."""
    basis = list(target.basis_gates) + ["measure", "barrier", "delay"]
    if target.two_qubit_native == "zz":
        circuit = _split_large_zz(circuit)
    lib = _equivalence_library(target)
    pm = PassManager([
        BasisTranslator(lib, basis),
        Optimize1qGatesDecomposition(basis=[g for g in ("rz", "sx", "x") if g in basis]),
        CommutativeCancellation(basis_gates=basis),
    ])
    return pm.run(circuit)


def to_simulable(native: QuantumCircuit) -> QuantumCircuit:
    """Rewrite custom native gates into ones Aer understands (zz -> rzz)."""
    out = native.copy_empty_like()
    for inst in native.data:
        if inst.operation.name == "zz":
            out.rzz(2 * math.pi * float(inst.operation.params[0]), *inst.qubits)
        else:
            out.append(inst.operation, inst.qubits, inst.clbits)
    return out
