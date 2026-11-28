"""Checkable-structure experiment templates: problems whose correct answer is cheap to verify classically."""
from __future__ import annotations

from qiskit import QuantumCircuit

from .devices import resolve_device
from .verify import hardware_aware_simulation


def ghz_parity_check_circuit(n_qubits: int) -> QuantumCircuit:
    if n_qubits < 2:
        raise ValueError("GHZ parity check needs at least 2 qubits")
    qc = QuantumCircuit(n_qubits, n_qubits)
    qc.h(0)
    for i in range(1, n_qubits):
        qc.cx(0, i)
    qc.measure(range(n_qubits), range(n_qubits))
    return qc


def verify_ghz_parity(counts: dict) -> dict:
    """Fidelity lower bound P(all-0)+P(all-1): exact to check at any qubit count, no simulation needed."""
    if not counts:
        return {"applicable": False, "note": "No counts available."}
    total = sum(counts.values())
    n = len(next(iter(counts)))
    z, o = "0" * n, "1" * n
    valid = counts.get(z, 0) + counts.get(o, 0)
    lb = valid / total if total else 0
    bad = sorted(((b, c) for b, c in counts.items() if b not in (z, o)), key=lambda kv: -kv[1])[:5]
    return {"applicable": True, "n_qubits": n, "fidelity_lower_bound": round(lb, 4), "valid_shots": valid,
            "total_shots": total, "top_invalid_bitstrings": bad,
            "verdict": f"GHZ fidelity lower bound is {round(lb, 3)} ({valid}/{total} shots on the only two valid outcomes)."}


def graph_coloring_oracle_circuit(edges: list, n_vertices: int, p_layers: int = 3, gamma: float = 1.0,
                                  beta: float = 0.8) -> QuantumCircuit:
    """LNAA-style oracle amplifying valid 2-colorings: RZZ phase kick per edge + RX mixing."""
    if n_vertices < 2:
        raise ValueError("Graph coloring oracle needs at least 2 vertices")
    for i, j in edges:
        if not (0 <= i < n_vertices and 0 <= j < n_vertices):
            raise ValueError(f"Edge {(i, j)} references a vertex outside 0..{n_vertices - 1}")
    qc = QuantumCircuit(n_vertices, n_vertices)
    qc.h(range(n_vertices))
    for _ in range(p_layers):
        for i, j in edges:
            qc.rzz(-gamma, i, j)
        qc.rx(beta, range(n_vertices))
    qc.measure(range(n_vertices), range(n_vertices))
    return qc


def verify_graph_coloring(counts: dict, edges: list, top_n: int = 10) -> dict:
    if not counts:
        return {"applicable": False, "note": "No counts available."}
    total = sum(counts.values())
    valid = lambda b: all(b[i] != b[j] for i, j in edges)  # noqa: E731
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])[:top_n]
    top = [{"bitstring": b, "shots": c, "fraction": round(c / total, 4), "valid_coloring": valid(b)} for b, c in ranked]
    vs = sum(c for b, c in counts.items() if valid(b))
    found = any(t["valid_coloring"] for t in top)
    return {"applicable": True, "top_candidates": top, "valid_shots": vs, "total_shots": total,
            "valid_fraction": round(vs / total, 4) if total else 0, "any_valid_coloring_found": found,
            "verdict": ("Found a verified-valid 2-coloring among the amplified candidates." if found else
                        "No valid 2-coloring among the top candidates — the graph may not be bipartite, or the "
                        "oracle needs more layers/shots.")}


def run_ghz_parity_check(n_qubits: int, device: str = "ionq-forte-1", shots: int = 4096, *, source: str = "auto",
                         seed: int | None = 1234) -> dict:
    dev = resolve_device(device, source)
    sim = hardware_aware_simulation(ghz_parity_check_circuit(n_qubits), dev, shots, seed)
    if "error" in sim:
        return {"error": sim["error"]}
    return {"n_qubits": n_qubits, "device": dev.name, "simulation_type": sim["simulation_type"],
            **verify_ghz_parity(sim["counts"])}


def run_graph_coloring_search(edges: list, n_vertices: int, device: str = "ionq-forte-1", p_layers: int = 3,
                              gamma: float = 1.0, beta: float = 0.8, shots: int = 4096, top_n: int = 10, *,
                              source: str = "auto", seed: int | None = 1234) -> dict:
    dev = resolve_device(device, source)
    sim = hardware_aware_simulation(graph_coloring_oracle_circuit(edges, n_vertices, p_layers, gamma, beta),
                                    dev, shots, seed)
    if "error" in sim:
        return {"error": sim["error"]}
    return {"n_vertices": n_vertices, "edges": edges, "device": dev.name, "simulation_type": sim["simulation_type"],
            **verify_graph_coloring(sim["counts"], edges, top_n)}
