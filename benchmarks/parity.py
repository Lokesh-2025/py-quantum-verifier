"""Parity check: this library vs the reference MCP tool's own verify() pipeline, on the same inputs.

Read-only with respect to the reference checkout (default ~/quantum-verifier, override with
PQV_REFERENCE_DIR): modules are imported without writing bytecode, its memory database is redirected to a
temp file, and its `providers.ibm` module (which opens its own database at import) is replaced by an in-memory
stub. No network, no keys, no hardware.

What each side runs
  * IBM  : reference adapters/ibm.py pipeline against qiskit-ibm-runtime's FakeFez (recorded calibration) vs
           this library on a Calibration built from the *same* FakeFez properties.
  * IonQ : reference pipeline with the real qiskit-ionq *native* target for transpiling, but IonQ's cloud
           simulator replaced by a local Aer depolarizing sim at the same rates as this library's preset
           (the cloud simulator needs a key). The unpatched-compiler (rzz bug) rows run the reference's
           gate_synthesis_check on a transpile that is *genuinely* missing the rzz->zz equivalence.

Needs (not installed by default): scipy, qiskit-ibm-runtime, qiskit-ionq.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import types
import warnings

warnings.filterwarnings("ignore")
sys.dont_write_bytecode = True
os.environ["IONQ_API_KEY"] = "parity-harness-not-a-real-key"
os.environ.pop("TURSO_DATABASE_URL", None)
os.environ.pop("TURSO_AUTH_TOKEN", None)

REF = os.path.expanduser(os.getenv("PQV_REFERENCE_DIR", "~/quantum-verifier"))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from types import SimpleNamespace as NS  # noqa: E402

from qiskit import QuantumCircuit, qasm2, transpile  # noqa: E402

from run_benchmark import cases  # noqa: E402

SHOTS, TOL = 4096, 0.3


def find_key(obj, key):
    """First nested dict containing ``key`` (the reference nests its gate-synthesis result)."""
    if isinstance(obj, dict):
        if key in obj:
            return obj
        for v in obj.values():
            hit = find_key(v, key)
            if hit:
                return hit
    return None


def base_cases():
    return [c for c in cases() if not c.buggy_compiler]


# ------------------------------------------------------------ step A: unpatched IonQ transpiles (before the
# reference is imported, because importing it registers the rzz->zz equivalence globally)
def ionq_native_backend():
    from qiskit_ionq import IonQProvider
    return IonQProvider("parity-harness").get_backend("qpu.forte-1", gateset="native")


def unpatched_transpiles():
    from py_quantum_verifier.native import _split_large_zz
    backend = ionq_native_backend()
    out = {}
    for c in cases():
        if any(i.operation.name == "rzz" for i in c.circuit.data):
            # the reference splits large-angle rzz *before* transpiling; do the same, then transpile unpatched
            out[c.name] = (c.circuit, transpile(_split_large_zz(c.circuit), backend=backend, optimization_level=1))
    return out


# ------------------------------------------------------------ step B: load the reference, safely
def load_reference():
    tmp = tempfile.mkdtemp(prefix="pqv-parity-")
    sys.path.insert(0, REF)
    import providers  # real package, empty __init__

    from qiskit_ibm_runtime.fake_provider import FakeFez
    fez = FakeFez()
    fake_ibm = types.ModuleType("providers.ibm")

    def _cx_errors_for_backend(props):
        errs = []
        for g in props.gates:
            if g.gate in {"cx", "ecr", "cz"} and g.parameters:
                errs.append(g.parameters[0].value)
        return errs

    fake_ibm._get_service = lambda: NS(backend=lambda name: fez)
    fake_ibm._cx_errors_for_backend = _cx_errors_for_backend
    fake_ibm.device_history = lambda *a, **k: {"snapshots": []}
    sys.modules["providers.ibm"] = fake_ibm
    providers.ibm = fake_ibm
    for mod, cls in (("adapters.pennylane_adapter", "PennyLaneAdapter"), ("adapters.cudaq_adapter", "CudaQAdapter")):
        m = types.ModuleType(mod)
        setattr(m, cls, type(cls, (), {}))
        sys.modules[mod] = m

    import core.memory as rmem
    rmem._DB_PATH = os.path.join(tmp, "reference_memory_copy.db")   # never the reference's own file
    import core.verifier as rv
    return rv, fez


def install_fake_ionq_cloud(real_native):
    """Reference IonQ path: real native transpile target, local Aer stand-in for IonQ's cloud simulator."""
    import qiskit_ionq
    from qiskit.quantum_info import Operator
    from qiskit.synthesis import OneQubitEulerDecomposer
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

    class Sim:
        def __init__(self):
            self.options = NS(noise_model="ideal")

        def set_options(self, noise_model):
            self.options = NS(noise_model=noise_model)

        def run(self, circuit, shots):
            nm = NoiseModel()
            nm.add_all_qubit_quantum_error(depolarizing_error(2e-4, 1), ["u"])
            nm.add_all_qubit_quantum_error(depolarizing_error(4e-3, 2), ["rzz"])
            nm.add_all_qubit_readout_error(ReadoutError([[1 - 3e-3, 3e-3], [3e-3, 1 - 3e-3]]))
            flat = circuit.copy_empty_like()
            for inst in circuit.data:
                if inst.operation.name in ("measure", "barrier"):
                    flat.append(inst.operation, inst.qubits, inst.clbits)
                elif inst.operation.name == "zz":
                    flat.rzz(2 * math.pi * float(inst.operation.params[0]), *inst.qubits)
                else:  # gpi / gpi2 -> single u gate (global phase irrelevant)
                    th, ph, lam = OneQubitEulerDecomposer("U3").angles(Operator(inst.operation).data)
                    flat.u(th, ph, lam, inst.qubits[0])
            res = AerSimulator(noise_model=nm, basis_gates=['u', 'rzz', 'measure']).run(flat, shots=shots).result()
            return NS(result=lambda: res)

    class Provider:
        def __init__(self, key):
            pass

        def get_backend(self, name, gateset="native"):
            return Sim() if name == "ionq_simulator" else real_native

    qiskit_ionq.IonQProvider = Provider


# ------------------------------------------------------------ run
def main() -> int:
    import itertools  # noqa: F401
    unpatched = unpatched_transpiles()
    real_native = ionq_native_backend()
    rv, fez = load_reference()
    install_fake_ionq_cloud(real_native)

    from py_quantum_verifier import verify_experiment
    from py_quantum_verifier.devices import _from_calibration, get_device
    from py_quantum_verifier.sources import calibration_from_properties

    cal = calibration_from_properties("ibm_fez", fez.properties(), list(fez.coupling_map.get_edges()))
    cal.source = "snapshot"   # same recorded numbers a snapshot would carry
    ibm_dev = _from_calibration(cal)
    ionq_dev = get_device("ionq-forte-1")

    rows, count_rows = [], []
    for c in base_cases():
        qasm = qasm2.dumps(c.circuit)
        for label, prov, ref_dev, mine_dev in (("ibm_fez(FakeFez)", "ibm", "ibm_fez", ibm_dev),
                                               ("ionq forte-1", "ionq", "forte-1", ionq_dev)):
            ref = rv.verify(qasm, prov, ref_dev, shots=SHOTS, expected_marked_bitstrings=c.claim,
                            expected_amplification=c.claim_amp, amplification_tolerance=TOL)
            mine = verify_experiment(c.circuit, mine_dev, shots=SHOTS, expected_marked_bitstrings=c.claim,
                                     expected_amplification=c.claim_amp, tolerance=TOL)
            rows.append((c.name, label, ref["verdict"], mine.status, ref.get("reason", ""), mine.reason))
            ref_gsc = find_key(ref, "two_qubit_gate_inflation_threshold_used")
            mine_gsc = mine.checks.get("gate_synthesis")
            if prov == "ionq" and ref_gsc and mine_gsc:
                count_rows.append((c.name, ref_gsc["transpiled_gate_count"], mine_gsc["native_gate_count"],
                                   ref_gsc["transpiled_two_qubit_gates"], mine_gsc["native_two_qubit_gates"]))

    # IonQ unpatched-compiler rows: reference check on a *real* unpatched transpile vs this library's emulation
    for name, (circ, t_qc) in unpatched.items():
        ref = rv.gate_synthesis_check(rv._decompose_large_angle_rzz(circ), t_qc)
        from py_quantum_verifier import gate_synthesis_check as mine_check
        mine = mine_check(circ, "ionq-forte-1", native_rzz_equivalence=False)
        rows.append((name + " [unpatched compiler]", "ionq forte-1", "GO" if ref["passed"] else "BLOCK",
                     "GO" if mine["passed"] else "BLOCK",
                     f"real transpile: {ref['logical_two_qubit_gates']}->{ref['transpiled_two_qubit_gates']} 2q, "
                     f"{ref['inflation_ratio']}x total",
                     f"emulated: {mine['logical_two_qubit_gates']}->{mine['native_two_qubit_gates']} 2q, "
                     f"{mine['inflation_ratio']}x total"))

    def category(verdict, reason):
        if verdict == "GO":
            return "GO"
        r = reason.lower()
        if r.startswith(("real transpile", "emulated")):
            return "synthesis"
        for key, cat in (("semantic", "semantic"), ("topology", "topology"), ("gate synthesis", "synthesis"),
                         ("gate-synthesis", "synthesis"), ("claimed signal", "ground_truth"),
                         ("cannot be reliably", "shot_budget"), ("not enough", "shot_budget"),
                         ("simulation failed", "ERROR"), ("failed", "ERROR"), ("shots is not", "shot_budget")):
            if key in r:
                return cat
        return "other"

    cat_differ = [r for r in rows if category(r[2], r[4]) != category(r[3], r[5])]
    from collections import Counter
    print("reference block categories:", dict(Counter(category(r[2], r[4]) for r in rows)))
    print("this library block categories:", dict(Counter(category(r[3], r[5]) for r in rows)))
    print(f"same verdict AND same block category: {len(rows) - len(cat_differ)}/{len(rows)}")
    differ = [r for r in rows if r[2] != r[3]]
    print(f"{len(rows)} comparisons, {len(differ)} differ\n")
    same_total = sum(1 for r in count_rows if r[1] == r[2])
    same_2q = sum(1 for r in count_rows if r[3] == r[4])
    print(f"IonQ native gate counts, reference vs this library ({len(count_rows)} circuits): "
          f"total identical {same_total}/{len(count_rows)}, two-qubit identical {same_2q}/{len(count_rows)}")
    for r in count_rows:
        if r[1] != r[2] or r[3] != r[4]:
            print(f"  count differs: {r[0]}: total {r[1]} vs {r[2]}, 2q {r[3]} vs {r[4]}")
    print()
    print(f"{'circuit':34} {'device':18} {'reference':9} {'this lib':9}")
    for r in rows:
        mark = "  <-- DIFFERS" if r[2] != r[3] else ""
        print(f"{r[0]:34} {r[1]:18} {r[2]:9} {r[3]:9}{mark}")
    if differ:
        print("\nDifferences:")
        for r in differ:
            print(f"- {r[0]} on {r[1]}: reference {r[2]} ({r[4][:150]}) vs this library {r[3]} ({r[5][:150]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
