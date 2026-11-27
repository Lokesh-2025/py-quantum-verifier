"""analyze_circuit_gradients: barren-plateau / dead-parameter check (needs PennyLane)."""
from __future__ import annotations

PENNYLANE_HINT = ('analyze_circuit_gradients needs PennyLane. Install it with: '
                  'pip install "py-quantum-verifier[pennylane]"')


def analyze_circuit_gradients(
    build_circuit_fn,
    params,
    n_qubits: int,
    observable=None,
    *,
    barren_plateau_threshold: float = 1e-2,
    near_zero_threshold: float = 1e-3,
) -> dict:
    """Autodiff the cost at ``params`` and flag barren plateaus / dead parameters.

    ``build_circuit_fn(params, wires)`` applies PennyLane gates (it is the
    *parameterized* definition — once exported to QASM every angle is bound and
    there is nothing left to differentiate). ``observable`` defaults to Z on
    wire 0.
    """
    try:
        import pennylane as qml
        from pennylane import numpy as pnp
    except ImportError as e:
        raise ImportError(PENNYLANE_HINT) from e

    obs = observable if observable is not None else qml.PauliZ(0)
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def cost(p):
        build_circuit_fn(p, wires=range(n_qubits))
        return qml.expval(obs)

    p = pnp.array(params, requires_grad=True)
    grad = pnp.atleast_1d(qml.grad(cost)(p))
    norm = float(pnp.linalg.norm(grad))
    dead = [i for i, g in enumerate(grad) if abs(float(g)) < near_zero_threshold]
    barren = norm < barren_plateau_threshold
    return {
        "n_params": len(p), "gradient_norm": round(norm, 6),
        "per_parameter_gradient": [round(float(g), 6) for g in grad],
        "near_zero_gradient_params": dead, "barren_plateau_risk": barren,
        "verdict": (f"Gradient norm {norm:.2e} < {barren_plateau_threshold:.0e}: likely barren plateau at "
                    "this point; optimizing this ansatz here will make negligible progress."
                    if barren else
                    f"Gradient norm {norm:.2e} is healthy; {len(dead)}/{len(p)} parameter(s) have "
                    "near-zero gradient (check for redundant or cancelling gates)."),
    }
