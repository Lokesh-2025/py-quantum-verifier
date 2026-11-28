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
#: Routing is randomized in the transpiler; take the best of this many fixed seeds so results are
#: deterministic and not hostage to one unlucky draw (the reference tool draws once, unseeded).
ROUTING_TRIALS = 8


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


def _expand_rzz(circuit: QuantumCircuit) -> QuantumCircuit:
    out = circuit.copy_empty_like()
    for inst in circuit.data:
        if inst.operation.name == "rzz":
            a, b = inst.qubits
            out.cx(a, b)
            out.rz(inst.operation.params[0], b)
            out.cx(a, b)
        else:
            out.append(inst.operation, inst.qubits, inst.clbits)
    return out


def to_native(circuit: QuantumCircuit, target: NativeTarget) -> QuantumCircuit:
    """Translate ``circuit`` to ``target``'s native basis (no routing)."""
    basis = list(target.basis_gates) + ["measure", "barrier", "delay"]
    if target.two_qubit_native == "zz":
        circuit = _split_large_zz(circuit)
        if not target.direct_rzz:
            # An unpatched compiler has no direct rzz -> ZZ rule and falls back to the generic cx decomposition.
            # Expand explicitly so this does not depend on what else has registered into Qiskit's global library.
            circuit = _expand_rzz(circuit)
    lib = _equivalence_library(target)
    pm = PassManager([
        BasisTranslator(lib, basis),
        Optimize1qGatesDecomposition(basis=[g for g in ("rz", "sx", "x") if g in basis]),
        CommutativeCancellation(basis_gates=basis),
    ])
    return pm.run(circuit)


def to_simulable(native: QuantumCircuit) -> QuantumCircuit:
    """Rewrite custom native gates into ones Aer understands (zz -> rzz)."""
    if any(i.operation.name in ("gpi", "gpi2") for i in native.data):
        from . import ionq_native
        native = ionq_native.to_aer(native)
    out = native.copy_empty_like()
    for inst in native.data:
        if inst.operation.name == "zz":
            out.rzz(2 * math.pi * float(inst.operation.params[0]), *inst.qubits)
        else:
            out.append(inst.operation, inst.qubits, inst.clbits)
    return out


def build_target(calibration):
    """Qiskit Target (real coupling map + per-qubit/pair errors) from a Calibration."""
    cached = getattr(calibration, "_target", None)
    if cached is not None:
        return cached
    from qiskit.circuit import Measure
    from qiskit.circuit.library import CZGate, RZGate, SXGate, XGate
    from qiskit.transpiler import InstructionProperties, Target

    n = calibration.num_qubits or (1 + max(max(e) for e in calibration.coupling_edges))
    target = Target(num_qubits=n)
    theta = Parameter("theta")
    qs = range(n)
    target.add_instruction(RZGate(theta), {(q,): InstructionProperties(error=0.0, duration=0.0) for q in qs})
    for gate in (SXGate(), XGate()):
        target.add_instruction(gate, {
            (q,): InstructionProperties(error=calibration.gate1q_error.get((q, gate.name), 0.0),
                                        duration=calibration.gate1q_length_ns.get((q, gate.name), 32.0) * 1e-9)
            for q in qs})
    target.add_instruction(CZGate(), {
        e: InstructionProperties(error=calibration.pair_error.get(e, 0.0),
                                 duration=calibration.pair_length_ns.get(e, 68.0) * 1e-9)
        for e in calibration.coupling_edges})
    target.add_instruction(Measure(), {
        (q,): InstructionProperties(error=calibration.readout_error.get(q, 0.0)) for q in qs})
    calibration._target = target
    return target


def compile_for_device(circuit: QuantumCircuit, device) -> QuantumCircuit:
    """Translate (and, when a real coupling map is known, route) onto ``device``.

    With real IBM calibration this transpiles against the device's actual
    coupling map and per-qubit errors, so routing overhead is visible. Without
    one (built-in presets) only basis translation is performed.
    """
    cal = device.calibration
    if cal is not None and cal.coupling_edges and device.target.two_qubit_native == "cz":
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        target = build_target(cal)
        best = None
        for seed in range(ROUTING_TRIALS):
            out = generate_preset_pass_manager(optimization_level=1, target=target, seed_transpiler=seed).run(circuit)
            key = (sum(1 for i in out.data if len(i.qubits) == 2 and i.operation.name != "measure"), out.size())
            if best is None or key < best[0]:
                best = (key, out)
        return best[1]
    if device.target.two_qubit_native == "zz":
        from . import ionq_native
        if ionq_native.available():
            return ionq_native.compile_native(circuit, device.target, device.name)
    return to_native(circuit, device.target)
