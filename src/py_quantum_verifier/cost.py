"""Cost and runtime estimates: IBM QPU minutes and IonQ dollars. Read-only; never submits anything."""
from __future__ import annotations

from qiskit import QuantumCircuit

from . import turso
from .circuits import as_circuit
from .devices import resolve_device
from .ionq_native import gateset_info
from .native import compile_for_device
from .devices import get_device

# IonQ pricing facts, copied from the reference tool (two real data points; see estimate_ionq_cost).
JOB_FLOOR_USD = 168.20
_HIGH_RATE = (3294.87 - JOB_FLOOR_USD) / 600       # original single-circuit point (deliberately conservative)
_LOW_RATE = (238.956544 - JOB_FLOOR_USD) / 36      # real batched job, 2026-08-13
FLOOR_MAX_2Q_GATES = 20


def estimate_ionq_gates(circuit, device: str = "ionq-forte-1") -> dict:
    """Native gate counts for an IonQ-style target. Large-angle rzz is split into valid native ZZ chunks first."""
    qc = as_circuit(circuit)
    dev = get_device(device)
    native = compile_for_device(qc, dev)  # real qiskit-ionq native set when installed; includes large-angle rzz split
    ops = dict(native.count_ops())
    info = gateset_info()
    one_q = sum(v for k, v in ops.items() if k not in ("zz", "measure", "barrier", "delay"))
    return {"target_device": dev.name, "num_qubits_in_circuit": qc.num_qubits, "native_gate_counts": ops,
            "one_qubit_gates": one_q,
            "two_qubit_gates": ops.get("zz", 0), "total_native_gates": sum(v for k, v in ops.items() if k != "measure"),
            "gate_set": info["gate_set"], "vendor_native": info["vendor_native"],
            "note": ("Vendor native gate set via qiskit-ionq (gpi, gpi2, zz)." if info["vendor_native"] else
                     "Built-in native-gate model (rz/sx/x/zz): " + info["note"] + ".")}


def estimate_ionq_cost(circuits, shots: int = 4096) -> dict:
    """Dollar range for ONE batched IonQ job. Above the floor this is a wide range on purpose (two real data
    points disagree by 2.65x on the per-gate rate); budget for the high end."""
    if isinstance(circuits, (str, QuantumCircuit)):
        circuits = [circuits]
    per, max_2q = [], 0
    for i, c in enumerate(circuits):
        est = estimate_ionq_gates(c)
        two_q = est["two_qubit_gates"]
        max_2q = max(max_2q, two_q)
        per.append({"circuit_index": i, "num_qubits": est["num_qubits_in_circuit"], "two_qubit_gates": two_q,
                    "one_qubit_gates": est["one_qubit_gates"]})
    at_floor = max_2q <= FLOOR_MAX_2Q_GATES
    low = high = JOB_FLOOR_USD
    if not at_floor:
        low, high = JOB_FLOOR_USD + _LOW_RATE * max_2q, JOB_FLOOR_USD + _HIGH_RATE * max_2q
    return {"num_circuits_in_batch": len(circuits), "shots_per_circuit": shots, "per_circuit": per,
            "job_floor_usd": JOB_FLOOR_USD, "likely_at_floor": at_floor,
            "estimated_total_usd_low": round(low, 2), "estimated_total_usd_high": round(high, 2),
            "confidence": ("high — verified empirically for circuits in this size range" if at_floor else
                           "LOW — two real data points disagree on the per-gate rate by 2.65x; budget for the HIGH end."),
            "note": "ONE job (batched): all circuits share one floor."}


def conservative_ionq_cost(circuits) -> float:
    """Budget-refusal estimate: the higher of the two known rates, over the floor only above 20 two-qubit gates."""
    if isinstance(circuits, (str, QuantumCircuit)):
        circuits = [circuits]
    max_2q = max((estimate_ionq_gates(c)["two_qubit_gates"] for c in circuits), default=0)
    return JOB_FLOOR_USD if max_2q <= FLOOR_MAX_2Q_GATES else JOB_FLOOR_USD + _HIGH_RATE * max_2q


def _pending_jobs(device_name: str, dev) -> tuple[int | None, str]:
    if dev.calibration is None or dev.calibration.source == "builtin":
        return None, "unknown (built-in preset; no queue data)"
    if dev.calibration.source == "live":
        return None, "unknown (live queue lookup needs a service handle; pass pending_jobs=)"
    try:
        rows = turso.execute("SELECT pending_jobs, ts FROM device_snapshots WHERE name = ? AND pending_jobs IS NOT NULL "
                             "ORDER BY ts DESC LIMIT 1", (device_name,))
    except turso.RemoteUnavailable:
        return None, "unknown (no internet)"
    return (int(rows[0][0]), f"snapshot database, {rows[0][1]}") if rows else (None, "unknown (no snapshot)")


def estimate_runtime(circuit, device: str, shots: int = 1024, *, source: str = "auto", max_age_hours: float = 6.0,
                     pending_jobs: int | None = None) -> dict:
    """Estimate IBM QPU minutes: queue wait (30 s per pending job) + execution (shots x depth x 1us + 2 s)."""
    qc = as_circuit(circuit)
    dev = resolve_device(device, source, max_age_hours=max_age_hours)
    isa = compile_for_device(qc, dev)
    depth = isa.depth()
    pend, pend_src = (pending_jobs, "caller-supplied") if pending_jobs is not None else _pending_jobs(dev.name, dev)
    queue_s = (pend or 0) * 30
    exec_s = shots * depth * 1e-6 + 2
    total = queue_s + exec_s
    out = {"device": dev.name, "shots": shots, "circuit_depth_after_transpile": depth,
           "num_qubits": qc.num_qubits, "pending_jobs_in_queue": pend, "pending_jobs_source": pend_src,
           "queue_wait_estimate_mins": round(queue_s / 60, 2), "execution_estimate_mins": round(exec_s / 60, 4),
           "total_estimate_mins": round(total / 60, 2), "calibration": dev.provenance}
    if out["total_estimate_mins"] > 10:
        out["warning"] = f"This job may cost ~{out['total_estimate_mins']} min."
    return out
