"""py-quantum-verifier: pre-flight checks for quantum circuits, with real calibration data when available."""
from . import memory
from ._optional import optional_features
from .account import ibm_account_check, ionq_account_check
from .calibration import Calibration
from .checks import gate_synthesis_check, semantic_check, topology_check
from .checks_extra import (
    aggregate_significance, check_taxonomy, detect_reversed_bitstring_convention, detect_stale_job_result,
    detect_suspicious_register_mapping, ground_truth_check, ground_truth_significance_test,
    holm_bonferroni_adjust, required_shots_check,
)
from .compilers import diff_compilers
from .cost import estimate_ionq_cost, estimate_ionq_gates, estimate_runtime
from .devices import Device, NoiseSpec, get_device, list_devices, resolve_device
from .falsify import FalsificationReport, build_control_circuit, falsify_claim
from .gradients import analyze_circuit_gradients
from .history import (
    HistoryUnavailable, audit_calibration_telemetry, best_connected_qubits, best_qubits, best_qubits_for_reproducibility, check_chip_identity, compare_devices,
    device_history, device_on_date, device_profile, get_alerts, get_device_details, queue_status, route_job,
)
from .intelligence import estimate_tolerance_band, recommend_tolerance
from .ionq_devices import ionq_compare_devices, ionq_devices
from .jobs import cancel_job, ionq_preflight, job_results, job_status, list_jobs, submit_job, sync_memory_for_job
from .memory import (
    memory_summary, shadow_mode_disagreement_log, tolerance_v2_disagreement_log, verdict_track_record,
)
from .optimal import find_optimal_backend
from .repro import repro_score, start_repro_experiment
from .robust import find_robust_circuit
from .sources import SourceUnavailable
from .stabilizer import (
    classical_reduction_check, is_clifford_circuit, verify_stabilizer_circuit, verify_stabilizer_hardware_result,
)
from .templates import (
    ghz_parity_check_circuit, graph_coloring_oracle_circuit, run_ghz_parity_check, run_graph_coloring_search,
    verify_ghz_parity, verify_graph_coloring,
)
from .verdict import Verdict
from .verify import verify_experiment

correct_for_multiple_comparisons = aggregate_significance

__version__ = "0.2.0"

__all__ = [
    # core
    "verify_experiment", "falsify_claim", "find_robust_circuit", "find_optimal_backend", "gate_synthesis_check",
    "analyze_circuit_gradients", "diff_compilers", "Verdict", "FalsificationReport",
    # devices & data
    "Calibration", "Device", "NoiseSpec", "get_device", "resolve_device", "list_devices", "SourceUnavailable", "HistoryUnavailable",
    "best_qubits", "best_connected_qubits", "best_qubits_for_reproducibility", "device_history", "device_profile", "device_on_date",
    "get_alerts", "check_chip_identity", "compare_devices",
    # tolerance & memory
    "recommend_tolerance", "estimate_tolerance_band", "memory", "memory_summary", "verdict_track_record",
    "shadow_mode_disagreement_log", "tolerance_v2_disagreement_log",
    # checks
    "semantic_check", "topology_check", "ground_truth_check", "ground_truth_significance_test",
    "required_shots_check", "detect_reversed_bitstring_convention", "detect_suspicious_register_mapping",
    "detect_stale_job_result", "holm_bonferroni_adjust", "aggregate_significance",
    "correct_for_multiple_comparisons", "check_taxonomy", "build_control_circuit",
    # stabilizer & templates
    "is_clifford_circuit", "verify_stabilizer_circuit", "verify_stabilizer_hardware_result",
    "classical_reduction_check", "ghz_parity_check_circuit", "verify_ghz_parity", "run_ghz_parity_check",
    "graph_coloring_oracle_circuit", "verify_graph_coloring", "run_graph_coloring_search",
    # cost, accounts, jobs
    "estimate_ionq_cost", "estimate_ionq_gates", "estimate_runtime", "ibm_account_check", "ionq_account_check",
    "submit_job", "job_status", "job_results", "sync_memory_for_job", "cancel_job", "list_jobs", "ionq_preflight",
    "get_device_details", "queue_status", "route_job", "optional_features",
    # repro, telemetry audit, IonQ devices
    "start_repro_experiment", "repro_score", "audit_calibration_telemetry", "ionq_devices", "ionq_compare_devices",
]
