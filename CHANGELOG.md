# Changelog

## 0.2.0

Functional parity with the reference verifier, from a plain Python library (no assistant or server needed).
It still works with zero keys and no internet.

### New since 0.1.0

- **Parity with the reference verifier.** The full pre-flight pipeline: semantic, topology, classical reduction
  (exact stabilizer path), register mapping, shot budget, ideal and hardware-aware simulation, gate synthesis
  (20x total, 1.5x tunable / 2.5x fixed-angle two-qubit limits), stale-result, fidelity cross-check, ground truth with
  a TOST significance test and bit-order check. A side-by-side comparison against the reference
  (`benchmarks/parity.py`): 61 comparisons, 0 differ in verdict or block category; IonQ native gate counts identical
  on all 22 IonQ circuits.
- **Three data sources, always reported:** live (your IBM/IonQ keys), snapshot (public read-only history database,
  default at most 6 h old), built-in presets. Every result states the source, device, vendor calibration time and the
  exact data age. An explicit `source="live"`/`"snapshot"` raises instead of silently using built-in numbers. With real
  IBM calibration circuits are transpiled onto the real coupling map, so routing overhead is visible.
- **History tools:** `device_history`, `device_profile`, `device_on_date`, `get_alerts`, `check_chip_identity`,
  `best_qubits`, `best_qubits_for_reproducibility`, `compare_devices`, `queue_status`, `route_job`.
- **`best_connected_qubits`:** the best group of n qubits that is connected on the real coupling map; skips dead
  couplers; flags snapshots whose readout and pair data come from different calibrations.
- **Tolerance and memory:** `recommend_tolerance`, a statistical + systematic tolerance estimator, `find_optimal_backend`
  (now also ranks IonQ devices), and an opt-in local SQLite memory (off by default, never uploaded) with
  `verdict_track_record`.
- **More verification tools:** stabilizer verification, `falsify_claim` and `find_robust_circuit` on real device data,
  TKET diff, gradient check, GHZ-parity and graph-coloring templates.
- **Jobs behind the verifier gate:** `submit_job`, `job_status`, `job_results`, `cancel_job`, `list_jobs`, account,
  quota and budget checks. Every submission is refused on BLOCK, real hardware needs `confirm_real_hardware=True`, and
  quota/budget is checked first.
- **Repro experiments** (`start_repro_experiment`, `repro_score`), gated the same way and budget-checked for all runs.
- **Telemetry audit** (`audit_calibration_telemetry`): does the calibration data itself look like real measurements.
- **IonQ:** the real native gate set (`gpi`, `gpi2`, `zz`) when `qiskit-ionq` is installed; IonQ's free cloud simulator
  when a key is set (never a QPU), with the local Aer model as the reported fallback; `ionq_devices` and
  `ionq_compare_devices`.
- **Credentials from `.env`** (never overriding the environment); the memory file location is yours.
- Standard MIT `LICENSE`, fuller package metadata, `qiskit>=2.0,<3`.

### Honest limits

- Live job submission has not been tested on real hardware (only with mocks); the live IBM job paths are unverified.
- The CUDA-Q cross-check is untested.
- Verified live by the author on 2026-11-28: IonQ characterization, cloud simulator, device list and budget; IBM live
  `best_qubits`, `best_connected_qubits` and `verify_experiment`.
- A `GO` means the checks passed, not that the circuit is correct or will run well on hardware.

Every judgment call and intentional difference from the reference is in `DECISIONS.md`.
