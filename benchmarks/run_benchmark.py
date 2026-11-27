"""Benchmark: 30 circuits x 2 device presets through verify_experiment and falsify_claim.

Usage:  python benchmarks/run_benchmark.py            # prints a Markdown table
        python benchmarks/run_benchmark.py --json out.json

Deterministic (fixed seeds). Fully offline.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass

from qiskit import QuantumCircuit

from py_quantum_verifier import falsify_claim, get_device, verify_experiment

SHOTS = 4096
DEVICES = ["ibm-heron", "ionq-forte-1"]


@dataclass
class Case:
    name: str
    family: str
    circuit: QuantumCircuit
    buggy_compiler: bool = False      # emulate a compiler lacking the direct rzz -> zz equivalence
    claim: list | None = None         # bitstrings claimed to be amplified (GHZ/Bell-style claims)
    claim_amp: float | None = None
    broken: bool = False              # circuit is missing the H, so its "entanglement" is fake


def measured(qc: QuantumCircuit) -> QuantumCircuit:
    qc.measure(range(qc.num_qubits), range(qc.num_qubits))
    return qc


def ghz(n, *, star=False, forget_h=False) -> QuantumCircuit:
    qc = QuantumCircuit(n, n)
    if not forget_h:
        qc.h(0)
    for i in range(1, n):
        qc.cx(0 if star else i - 1, i)
    return measured(qc)


def qaoa(n, p, gamma=0.8, beta=0.4) -> QuantumCircuit:
    qc = QuantumCircuit(n, n)
    qc.h(range(n))
    for layer in range(p):
        for i in range(n):
            qc.rzz(gamma * (layer + 1), i, (i + 1) % n)
        qc.rx(2 * beta, range(n))
    return measured(qc)


def ansatz(n, layers, theta=0.37) -> QuantumCircuit:
    qc = QuantumCircuit(n, n)
    for l in range(layers):
        for i in range(n):
            qc.ry(theta * (i + 1) + 0.1 * l, i)
            qc.rz(theta / (i + 2), i)
        for i in range(n - 1):
            qc.cx(i, i + 1)
    return measured(qc)


def rzz_pair(theta) -> QuantumCircuit:
    qc = QuantumCircuit(2, 2)
    qc.h([0, 1])
    qc.rzz(theta, 0, 1)
    qc.h([0, 1])
    return measured(qc)


def rzz_chain(n, theta=0.9) -> QuantumCircuit:
    qc = QuantumCircuit(n, n)
    qc.h(range(n))
    for i in range(n - 1):
        qc.rzz(theta, i, i + 1)
    qc.h(range(n))  # rotate back so the output depends on the rzz layer
    return measured(qc)


def cases() -> list[Case]:
    cs: list[Case] = []
    cs.append(Case("bell", "Bell", ghz(2), claim=["00", "11"], claim_amp=2.0 * 0.8))
    cs.append(Case("bell-forgot-H", "Bell", ghz(2, forget_h=True), claim=["00", "11"], claim_amp=2.0 * 0.8, broken=True))
    for n in (3, 4, 5, 6):
        cs.append(Case(f"ghz{n}", "GHZ", ghz(n), claim=["0" * n, "1" * n], claim_amp=2 ** (n - 1) * 0.8))
    for n in (5, 6):
        cs.append(Case(f"ghz{n}-star", "GHZ (star fan-out)", ghz(n, star=True),
                       claim=["0" * n, "1" * n], claim_amp=2 ** (n - 1) * 0.8))
    cs.append(Case("ghz4-forgot-H", "GHZ", ghz(4, forget_h=True), claim=["0000", "1111"], claim_amp=8 * 0.8, broken=True))
    for n in (3, 4, 5, 6):
        cs.append(Case(f"qaoa-p1-n{n}", "QAOA", qaoa(n, 1)))
    cs.append(Case("qaoa-p2-n4", "QAOA", qaoa(4, 2)))
    for n in (3, 4, 5):
        cs.append(Case(f"ansatz-n{n}", "Variational ansatz", ansatz(n, 2)))
    cs.append(Case("ansatz-n4-zero-params", "Variational ansatz", ansatz(4, 2, theta=0.0), broken=True))
    for th in (0.3, 1.2, 2.5):
        cs.append(Case(f"rzz-pair-{th}", "rzz", rzz_pair(th)))
    cs.append(Case("rzz-chain-n4", "rzz", rzz_chain(4)))
    # buggy / unoptimized-compiler variants of the rzz-bearing circuits
    for c in [c for c in cs if c.family in ("QAOA", "rzz")][:8]:
        cs.append(Case(c.name + "-buggy-compiler", c.family, c.circuit, buggy_compiler=True))
    return cs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="write per-run results to this path")
    args = ap.parse_args()
    cs = cases()
    assert len(cs) == 30, len(cs)

    rows, summary = [], {}
    for dname in DEVICES:
        base = get_device(dname)
        s = Counter()
        for c in cs:
            dev = base.with_native_equivalences(False) if c.buggy_compiler else base
            v = verify_experiment(c.circuit, dev, shots=SHOTS, expected_marked_bitstrings=c.claim,
                                  expected_amplification=c.claim_amp, tolerance=0.3)
            gsc = v.checks.get("gate_synthesis", {})
            kind = ("topology" if "Topology" in v.reason else
                    "synthesis" if "Gate-synthesis" in v.reason else
                    "ground_truth" if v.blocked and "ground_truth" in v.checks else
                    "other") if v.blocked else None
            row = {"device": dname, "circuit": c.name, "family": c.family, "verify": v.status,
                   "block_kind": kind, "two_qubit_inflation": gsc.get("two_qubit_inflation_ratio")}
            s["runs"] += 1
            s[v.status] += 1
            if kind:
                s["block_" + kind] += 1
            if c.buggy_compiler:
                s["buggy_runs"] += 1
                s["buggy_blocked"] += kind == "synthesis"
            else:
                s["clean_rzz_runs"] += c.family in ("QAOA", "rzz")
                s["clean_rzz_blocked_synth"] += c.family in ("QAOA", "rzz") and kind == "synthesis"

            has_ent = any(i.operation.name in ("cx", "rzz") for i in c.circuit.data)
            if has_ent:
                f = falsify_claim(c.circuit, dev, c.claim, shots=SHOTS)
                row.update(falsify=f.verdict, isolated_effect=f.isolated_effect, tvd=f.tvd)
                s["falsify_runs"] += 1
                s["falsify_rejected"] += not f.supported
                if c.broken:
                    s["broken_runs"] += 1
                    s["broken_passed_verify"] += v.go
                    s["broken_rejected_falsify"] += not f.supported
                else:
                    s["sound_falsify_rejected"] += not f.supported
                    s["sound_falsify_runs"] += 1
            rows.append(row)
        summary[dname] = dict(s)

    pct = lambda a, b: f"{100 * a / b:.1f}%" if b else "n/a"  # noqa: E731
    print("| Metric | " + " | ".join(DEVICES) + " |")
    print("|---|" + "---|" * len(DEVICES))
    lines = [
        ("Circuits run", lambda s: f"{s['runs']}"),
        ("verify_experiment GO", lambda s: f"{s['GO']} ({pct(s['GO'], s['runs'])})"),
        ("verify_experiment BLOCK", lambda s: f"{s['BLOCK']} ({pct(s['BLOCK'], s['runs'])})"),
        ("  of which gate-synthesis inflation", lambda s: f"{s['block_synthesis']}"),
        ("  of which topology (routing)", lambda s: f"{s['block_topology']}"),
        ("  of which ground-truth claim failed", lambda s: f"{s['block_ground_truth']}"),
        ("Buggy-compiler rzz variants caught", lambda s: f"{s['buggy_blocked']}/{s['buggy_runs']}"),
        ("Clean-compiler rzz circuits falsely blocked", lambda s: f"{s['clean_rzz_blocked_synth']}/{s['clean_rzz_runs']}"),
        ("Fake-entanglement circuits passed by verify_experiment", lambda s: f"{s['broken_passed_verify']}/{s['broken_runs']}"),
        ("Fake-entanglement circuits rejected by falsify_claim", lambda s: f"{s['broken_rejected_falsify']}/{s['broken_runs']}"),
        ("Non-broken circuits rejected by falsify_claim (weak/no entanglement effect)", lambda s: f"{s['sound_falsify_rejected']}/{s['sound_falsify_runs']}"),
    ]
    for label, fn in lines:
        print(f"| {label} | " + " | ".join(fn(Counter(summary[d])) for d in DEVICES) + " |")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"summary": summary, "runs": rows}, fh, indent=1)


if __name__ == "__main__":
    main()
