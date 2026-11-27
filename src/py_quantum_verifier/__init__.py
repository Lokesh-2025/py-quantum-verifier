"""py-quantum-verifier: deterministic, offline pre-flight checks for quantum circuits."""
from ._optional import optional_features
from .checks import gate_synthesis_check, semantic_check, topology_check
from .compilers import diff_compilers
from .devices import Device, NoiseSpec, get_device, list_devices
from .falsify import FalsificationReport, build_control_circuit, falsify_claim
from .gradients import analyze_circuit_gradients
from .robust import find_robust_circuit
from .verdict import Verdict
from .verify import ground_truth_check, verify_experiment

__version__ = "0.1.0"

__all__ = [
    "verify_experiment", "falsify_claim", "find_robust_circuit", "gate_synthesis_check",
    "analyze_circuit_gradients", "diff_compilers",
    "Verdict", "FalsificationReport", "Device", "NoiseSpec", "get_device", "list_devices",
    "semantic_check", "topology_check", "ground_truth_check", "build_control_circuit",
    "optional_features",
]
