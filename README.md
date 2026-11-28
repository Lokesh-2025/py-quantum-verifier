# py-quantum-verifier

Pre-flight hardware safety gate for quantum circuits. It catches native gate-synthesis blowups, routing inflation and
noise-floor false positives before you spend QPU time. It is a plain Python library: you import it and pass it a Qiskit
circuit and a device name.

```python
from py_quantum_verifier import verify_experiment, falsify_claim
from qiskit import QuantumCircuit
qc = QuantumCircuit(2, 2); qc.h(0); qc.cx(0, 1); qc.measure([0, 1], [0, 1])
print(verify_experiment(qc, "ibm_fez"))                    # GO (ibm_fez): All checks passed. [calibration: ...]
print(falsify_claim(qc, "ibm_fez", ["00", "11"]).verdict)  # SUPPORTED
```

It works with **zero keys and no internet**. With more access it uses real calibration data, and every result says which.

## Install

```bash
pip install py-quantum-verifier                  # core: qiskit>=2.0,<3, qiskit-aer, numpy, requests, python-dotenv
pip install "py-quantum-verifier[live]"          # + qiskit-ibm-runtime, qiskit-ionq (your own IBM/IonQ credentials)
pip install "py-quantum-verifier[pennylane]"     # + analyze_circuit_gradients
pip install "py-quantum-verifier[cuda]"          # + cudaq (optional exact-statevector cross-check)
pip install "py-quantum-verifier[tket]"          # + Qiskit-vs-TKET diffing
```

Heavy dependencies are optional and imported lazily, so the core install is small and identical on macOS, Windows and Linux.

## Where the numbers come from (always reported)

| Source | When | What you get |
|---|---|---|
| **live** | `IBM_QUANTUM_TOKEN` (or `IONQ_API_KEY`) is set, `[live]` installed, internet | Current calibration and real coupling map, read-only calls |
| **snapshot** | no keys, internet, snapshot polled at most 6 h ago (`max_age_hours`) | Latest calibration from the public history database (read-only, no credentials needed), real coupling map |
| **built-in** | otherwise | Typical-number presets, abstract topology (no real routing) |

```python
verify_experiment(qc, "ibm_fez")                       # auto: live > snapshot > built-in
verify_experiment(qc, "ibm_fez", source="snapshot")    # explicit: raises SourceUnavailable instead of falling back
verify_experiment(qc, "ibm-heron")                     # named presets are always built-in
```

Every `Verdict` carries `calibration` with the source, device, vendor calibration time **and the exact age of the data**,
e.g. `calibration: snapshot ibm_fez, vendor-measured 2026-11-27 21:56:07+00:00, data age 3.1h (polled 2026-11-28 ...)` or
`calibration: built-in typical numbers for ibm_fez (...why...)`. An explicit `source="live"` or `"snapshot"` never
silently uses built-in numbers. `max_age_hours` (default 6; `max_age_hours=2` works) controls snapshot freshness.

> **Note on freshness:** the shared snapshot collector currently runs roughly every 9 hours, so even the 6-hour limit
> means `auto` sometimes falls back to built-in numbers between collector runs (the reason is in the verdict). Pass
> `max_age_hours=24` if you accept older data.

### Which data source did this result use?

Every result says. `verdict.calibration` (a dict) and `verdict.provenance` (one line) give the source (`live` /
`snapshot` / `builtin`), the device, the vendor calibration time and the data age. `verdict.metrics["simulator"]` says
whether the noisy simulation ran on IonQ's free cloud simulator (`ionq-cloud-simulator`) or the local model
(`local-aer`), and `verdict.metrics["gate_set"]` says whether IonQ gate counts are the vendor's real native set or the
built-in model. Other results (`falsify_claim`, `find_robust_circuit`, history and device functions) carry the same
information in their `calibration` / `source` / `data_age_hours` fields.

### IonQ: native gates and simulator

* With `qiskit-ionq` installed (`pip install "py-quantum-verifier[live]"`), IonQ circuits are compiled onto its real
  native gate set (`gpi`, `gpi2`, `zz`), so counts match the vendor's. Without it a built-in `rz/sx/x/zz` model is used
  and the result says so.
* For real IonQ device names with `IONQ_API_KEY`, `qiskit-ionq` and internet, noisy simulation runs on **IonQ's free
  cloud simulator** (never a QPU). Otherwise the local Aer model runs. `source="live"` *requires* the cloud simulator
  and raises if it is unavailable; named presets (`ionq-forte-1`) are always local.

With real IBM calibration the circuit is transpiled onto the device's **actual coupling map**, so routing overhead is
visible (e.g. a 4-qubit QAOA ring: 4 logical two-qubit gates become 11 `cz` on `ibm_fez`). With built-in presets there is no
layout, so routing is invisible.

## Real bugs this catches

**Silent gate-synthesis blowup (`rzz` on IonQ-style native gates).** IonQ's native `ZZ` is tunable, so a logical
`rzz(θ)` should compile to exactly one native gate. If the compiler has no direct `rzz → zz` rule it silently falls back to
a generic `cx` decomposition: 2 native two-qubit gates plus a pile of single-qubit gates. The circuit still runs and looks
right; it just carries double the two-qubit error. With the real `qiskit-ionq` compiler an unpatched `rzz` becomes
2 `zz` + 33 single-qubit gates (`qiskit-ionq` 1.1.1). `gate_synthesis_check` blocks it (limits: two-qubit 1.5x for tunable native gates, 2.5x
for fixed-angle `cz`/`cx`/`ecr`, total 20x).

```python
from py_quantum_verifier import get_device, verify_experiment
unpatched = get_device("ionq-forte-1").with_native_equivalences(direct_rzz=False)   # emulates the missing rule
verify_experiment(qc_with_rzz, unpatched)    # BLOCK: 1 logical two-qubit gate(s) became 2 native ...
```

**Routing inflation.** On heavy-hex devices, qubits with more than 3 partners and rings force SWAPs. `topology_check`
flags the degree problem up front; with real calibration, the gate-synthesis check measures the actual routed overhead.

**Noise passed off as a signal.** A forgotten `h` before a `cx` gives `00` at 99%, which looks like a great Bell result.
`falsify_claim` builds a control with the entangling gates removed and runs both under the same noise; readout bias hits
both arms equally and cancels. If the control reproduces the signal, the claim is `NOT_SUPPORTED`.

**Claims the shot budget can't support.** `verify_experiment` computes the shots needed to separate a claimed
amplification from uniform noise and blocks under-powered runs up front.

## API

```python
from py_quantum_verifier import (verify_experiment, falsify_claim, find_robust_circuit, find_optimal_backend,
                                 best_qubits, device_history, recommend_tolerance)
```

| Area | Functions |
|---|---|
| Verification | `verify_experiment`, `falsify_claim`, `find_robust_circuit`, `gate_synthesis_check`, `semantic_check`, `topology_check`, `diff_compilers`, `analyze_circuit_gradients` |
| Pipeline checks | `ground_truth_check`, `ground_truth_significance_test` (TOST), `required_shots_check`, `detect_reversed_bitstring_convention`, `detect_suspicious_register_mapping`, `detect_stale_job_result`, `holm_bonferroni_adjust`, `aggregate_significance` / `correct_for_multiple_comparisons`, `check_taxonomy` |
| Stabilizer / templates | `verify_stabilizer_circuit`, `verify_stabilizer_hardware_result`, `classical_reduction_check`, `run_ghz_parity_check`, `run_graph_coloring_search` |
| Devices & history | `resolve_device`, `get_device_details`, `best_qubits`, `best_connected_qubits`, `best_qubits_for_reproducibility`, `device_history`, `device_profile`, `device_on_date`, `get_alerts`, `check_chip_identity`, `compare_devices`, `queue_status` |
| Backend choice & cost | `find_optimal_backend`, `route_job`, `estimate_runtime`, `estimate_ionq_cost`, `estimate_ionq_gates` |
| Tolerance & memory | `recommend_tolerance`, `estimate_tolerance_band`, `memory.enable(path)`, `memory_summary`, `verdict_track_record`, `shadow_mode_disagreement_log`, `tolerance_v2_disagreement_log` |
| Accounts & jobs | `ibm_account_check`, `ionq_account_check`, `ionq_preflight`, `submit_job`, `job_status`, `job_results`, `sync_memory_for_job`, `cancel_job`, `list_jobs` |
| Reproducibility & data trust | `start_repro_experiment`, `repro_score`, `audit_calibration_telemetry` |
| IonQ devices | `ionq_devices`, `ionq_compare_devices` (also used inside `find_optimal_backend`) |

`circuit` is a `QuantumCircuit` or an OpenQASM 2/3 string. `Verdict` has `.status` (`"GO"`/`"BLOCK"`), `.reason`,
`.checks` (every stage's raw result), `.metrics` and `.calibration`. History functions need the snapshot database and raise
`HistoryUnavailable` without internet (there is nothing offline to fall back to).

### Picking qubits: `best_connected_qubits`

`best_qubits` ranks qubits one by one, so the top few can be scattered across the chip. `best_connected_qubits` returns
the best group of `n` qubits that is **connected on the real coupling map**, scored by their readout errors plus the
two-qubit errors of the `n - 1` links the group needs (lower is better). It uses live data with keys, otherwise the
snapshot's pair data, and raises `SourceUnavailable` if there is no per-qubit data (e.g. IonQ, or offline).

```python
from py_quantum_verifier import best_connected_qubits
r = best_connected_qubits("ibm_fez", 5)
print(r["qubits"], r["links"], r["score"])      # e.g. [34, 35, 36, 37, 38] [[34, 35], [35, 36], ...] 0.0912
print(r["calibration"]["label"])                # source, vendor time and data age
```

Dead couplers (two-qubit error >= 0.5) are never used. It is a beam search, so it is the best group found rather than
a proof of the global optimum.

In snapshot mode the readout and pair rows are stored separately and can come from different calibrations. When they are
more than 1 hour apart, `calibration["consistency_note"]` says so (the numbers are not changed); live data is consistent.

### Tolerance and memory (off by default)

`tolerance=None` (default) resolves to a recommendation from your own recorded prediction-vs-reality history, else 0.5; the
value used and its source are in `Verdict.metrics`.

**Memory is OFF unless you turn it on.** While off, nothing is written anywhere. To turn it on, either call

```python
from py_quantum_verifier import memory
memory.enable("pqv_memory.db")      # a SQLite file at this path; created if missing
```

or set the environment variable (or a line in your `.env`) `PQV_MEMORY_DB=/path/to/pqv_memory.db` before importing.
The file is created exactly where you point it (a relative path is relative to the current directory) and is a plain
SQLite file you can open, copy or delete. **Nothing is ever uploaded**: it holds your own predictions, real results
you sync back with `sync_memory_for_job`, and repeat-run experiments. `memory.disable()` turns it off again;
`memory_summary()` and `verdict_track_record()` read it.

### Credentials and `.env`

Credentials (`IBM_QUANTUM_TOKEN`, `IONQ_API_KEY`, optional `IBM_INSTANCE`) are read from the environment and from a
`.env` file found in the current directory or a parent (loaded with python-dotenv; variables already set in the
environment are **never overwritten**). `.env` is git-ignored. `PQV_NO_DOTENV=1` disables loading. Keys are never stored.

### Submitting jobs (safety)

`submit_job` runs the verifier first and refuses on BLOCK, refuses anything that is not a free simulator unless
`confirm_real_hardware=True`, checks IBM quota / IonQ budget, and refuses on a recent calibration alert unless
`confirm_despite_drift_alert=True`. This library's own tests only use mocks and never reach real hardware.
`start_repro_experiment` (the same circuit N times, then `repro_score`) goes through exactly the same gate and checks
the quota/budget for all N runs first.

## What a GO means

**GO means the checks passed. It is not proof that the circuit is correct, and not a promise it will run well on
hardware.** Specifically, a GO says: the circuit is well-formed, it respects the device's connectivity rules, the
compiler did not silently inflate it past the limits, a claimed result is consistent with the noisy simulation, and
the shot budget can support the claim. The noise model is a simulation from calibration numbers (live, snapshot or
built-in typical numbers, whichever the result states), not a measurement of your job. A BLOCK means one named check
failed, and the reason says which.

## Parity with the reference tool

`benchmarks/parity.py` runs the reference tool's own verify pipeline (read-only, against a recorded `FakeFez`
calibration and the real `qiskit-ionq` native target) next to this library on identical inputs:
**61 comparisons, 0 differ** in verdict or block category, and the IonQ native gate counts (total and two-qubit) are
**identical for all 22 IonQ circuits** (`benchmarks/parity_results.txt`). Intentional differences
are listed in [`DECISIONS.md`](DECISIONS.md); the main ones are:

- IonQ noise: with a key, `qiskit-ionq` and internet the cloud simulator is used like the reference; otherwise a local
  Aer model (always reported). The parity runs below use the local stand-in because they need no key.
- IonQ native counts are the vendor's `gpi/gpi2/zz` when `qiskit-ionq` is installed; otherwise a built-in
  `rz/sx/x/zz` model (same two-qubit count) and the result says so.
- Routing takes the best of 8 fixed seeds, so results are deterministic (the reference draws once, unseeded).
- Job submission always passes the verifier gate and always needs explicit hardware confirmation.
- Ported: everything in the API table above, including repro experiments (`start_repro_experiment`, `repro_score`),
  `audit_calibration_telemetry`, `ionq_devices` and `ionq_compare_devices`.
- Not ported: job analytics, the hybrid-reduction loop, the parallel-rail search, the reference server's tool-usage
  telemetry and its per-request IBM token override (a library caller just sets the environment variable).

## Benchmark (synthetic suite)

These numbers describe this 30-circuit test suite with the built-in presets, not real hardware.

30 circuits (Bell, GHZ incl. star fan-out, QAOA, hardware-efficient ansätze, `rzz` pairs/chains, plus deliberately broken
and buggy-compiler variants) × 2 device presets, 4096 shots, fixed seeds, produced by `benchmarks/run_benchmark.py`:

| Metric | ibm-heron | ionq-forte-1 |
|---|---|---|
| Circuits run | 30 | 30 |
| `verify_experiment` GO | 28 (93.3%) | 22 (73.3%) |
| `verify_experiment` BLOCK | 2 (6.7%) | 8 (26.7%) |
| &nbsp;&nbsp;of which gate-synthesis inflation | 0 | 8 |
| &nbsp;&nbsp;of which topology (routing) | 2 | 0 |
| &nbsp;&nbsp;of which ground-truth claim failed | 0 | 0 |
| Buggy-compiler `rzz` variants caught | 0/8 (n/a: cz-native, 2 cz is the minimum) | 8/8 |
| Clean-compiler `rzz` circuits falsely blocked | 0/9 | 0/9 |
| Fake-entanglement circuits (missing `h`) passed by `verify_experiment` | 3/3 | 3/3 |
| Fake-entanglement circuits rejected by `falsify_claim` | 3/3 | 3/3 |
| Non-broken circuits rejected by `falsify_claim` | 2/27 | 2/27 |

- The 8 IonQ blocks are exactly the 8 buggy-compiler variants; none of the 9 clean `rzz` circuits is flagged.
- The fake-entanglement circuits show a ~99% "Bell/GHZ signal", so `verify_experiment` passes them. Only the control-circuit
  test in `falsify_claim` rejects them, which is why both exist.
- The 2 non-broken `falsify_claim` rejections are the `rzz(0.3)` pair and its duplicate: a rotation that small cannot be
  separated from noise.

Reproduce: `pip install -e ".[dev]" && python benchmarks/run_benchmark.py --json benchmarks/results.json`
(the parity run additionally needs `scipy`, `qiskit-ibm-runtime`, `qiskit-ionq` and a checkout of the reference tool).

## Limitations

- The "buggy compiler" is emulated (`Device.with_native_equivalences(direct_rzz=False)`); it matches the real
  `qiskit-ionq` transpiler's *verdicts* but not its exact gate counts.
- Built-in noise rates are representative presets, not live calibration data.
- Live IBM/IonQ paths need your own credentials (a skipped-by-default read-only test for the real IonQ API is in
  `tests/test_live_readonly.py`: `IONQ_API_KEY=... PQV_RUN_LIVE=1 pytest -m live tests/test_live_readonly.py`); IonQ live characterization, the IonQ cloud-simulator call, the IonQ device
  list and budget (`/projects`), and IBM live `best_qubits` / `best_connected_qubits` / `verify_experiment` were checked
  against the real services on 2026-11-28. **Still unverified:** the live IBM job paths, real IonQ job submission and the
  CUDA-Q cross-check (mock-tested or untested).
- A `GO` means the circuit passed these checks, not that it will work on hardware.

## Development

```bash
pip install -e ".[dev]"
pytest                          # offline; network tests are skipped
PQV_RUN_NETWORK=1 pytest tests/test_network.py   # optional: hits the public snapshot database
IONQ_API_KEY=... PQV_RUN_LIVE=1 pytest -m live tests/test_live_readonly.py   # optional: read-only, your own key
```

See [`CHANGELOG.md`](CHANGELOG.md) for what is new in 0.2.0 and [`DECISIONS.md`](DECISIONS.md) for every judgment call.

MIT licensed.
