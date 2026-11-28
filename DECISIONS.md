# Decisions

Judgment calls made while bringing this library to functional parity with the reference tool
(`~/quantum-verifier`), each with the reason. Intentional differences are marked **DIFFERS**.

## Scope

1. **The brief said "all milestones below" but no milestone list reached me** (only the M1–M5 headings in the
   second copy of the brief). I treated M1–M5 as written and derived the rest from the reference tool's README
   tool list (53 tools).
2. **Not ported** (research-specific or MCP-specific; listed so nobody assumes they exist):
   `start_repro_experiment`, `repro_score`, `audit_calibration_telemetry`, `job_analytics`,
   `run_hybrid_reduction_loop`, `run_parallel_rail_search`, `ionq_compare_devices`, `ionq_devices`
   (device listing), the MCP tool-invocation telemetry table, and the `use_ibm_token` request-scoped override
   (a server concern; a library caller just sets the environment variable).
   Ported as equivalents: everything else, including `route_job`, `queue_status`, `get_device_details`,
   `ionq_preflight`, `cancel_job`, `list_jobs`.

## Data sources

3. **Presets are always built-in in `auto` mode.** `"ibm-heron"`, `"ionq-forte-1"`, `"ideal"` never touch the
   network unless `source=` is passed explicitly. This keeps the original offline API (and its tests) unchanged.
   Real names (`ibm_fez`, `qpu.forte-1`, `forte-1`) go through live > snapshot > built-in.
4. **The 2-hour freshness limit is measured on when the snapshot was *polled*, not on the vendor calibration
   time.** IBM recalibrates about daily, so the vendor timestamp is almost always older than 2 h even for a
   perfectly fresh poll. Both are reported (`fetched_at`, `calibration_measured_at`).
   **Finding:** the public collector currently runs about every 9 hours (runs at 03:54, 13:24, 22:27 UTC on
   2026-11-27), so `auto` will usually fall through to built-in numbers between runs. `max_age_hours` is a parameter
   everywhere. The real fix is a more frequent collector; I did not change the 2 h rule.
5. **Explicit `source="live"` / `"snapshot"` raises `SourceUnavailable`**, never falls back. `auto` records *why*
   it fell through in the calibration note (e.g. "IBM_QUANTUM_TOKEN is not set; snapshot: 2.6h old (limit 2h)").
6. **`requests` is a core dependency** (not stdlib `urllib`): on python.org macOS builds the stdlib client fails TLS
   verification (`CERTIFICATE_VERIFY_FAILED`); `requests` ships `certifi`. The public read-only token is the only
   credential in the repo.
7. **The real coupling map is rebuilt from `pair_snapshots`.** In the public database `device_snapshots.coupling_map_edges`
   holds a *count* ("352"), not the edges.
8. **History needs the snapshot database; there is no offline fallback**, so history functions raise
   `HistoryUnavailable` with no internet instead of returning invented data. Live mode does not provide history
   either (vendor APIs expose only current calibration).
9. **`best_qubits` etc. use the same freshness rule** (default 2 h) for consistency; pass `max_age_hours`.
10. **IonQ live is read-only** (`/backends` + the characterization URL) and feeds a *local* Aer noise model. The
    reference instead runs IonQ's free cloud noisy simulator. **DIFFERS** (noise engine). The IonQ live parsing
    could not be verified against the real API here (no key) and is tested with mocks only.

## Verdict logic

11. **Gate synthesis limits:** total 20x, two-qubit 1.5x (tunable native `zz`) / 2.5x (fixed-angle `cz`/`cx`/`ecr`),
    as specified. Gate counting follows the reference: every gate except measure/barrier counts, `rz` included
    (the earlier version of this library excluded `rz` as virtual; removed for parity).
12. **IonQ native model is `rz/sx/x/zz`, not the vendor's `gpi/gpi2/zz`.** Total-gate ratios therefore differ in
    absolute value; the two-qubit ratio (what actually decides the rzz case) is the same. Validated against the real
    `qiskit-ionq` transpiler in `benchmarks/parity.py` (61/61 verdicts agree). **DIFFERS** in reported counts only.
13. **Large-angle `rzz`:** native ZZ spans ±0.25 turns, so the logical two-qubit baseline counts the legitimate chunks
    (the reference does the same by decomposing before comparing).
14. **Unpatched-compiler emulation** (`with_native_equivalences(direct_rzz=False)`) now expands `rzz` to `cx·rz·cx`
    explicitly. It used to rely on Qiskit's global equivalence library, which the reference's own import silently
    "fixed" (found by the parity harness).
15. **Routing is best-of-8 fixed seeds** (`native.ROUTING_TRIALS`). Qiskit's routing is randomized and the reference
    transpiles once with no seed, so it gives 11 or 14 `cz` for the same QAOA circuit run to run. Taking the best of 8
    makes results deterministic and never worse than a typical reference run. **DIFFERS** (slightly more lenient on an
    unlucky draw).
16. **Snapshot-backed IBM noise model** is built from per-qubit/pair numbers (depolarizing + thermal relaxation on
    1q gates, depolarizing on `cz`, asymmetric readout), the same recipe as Aer's `NoiseModel.from_backend` but not
    bit-identical. Fidelity cross-check and ground-truth verdicts can differ near a tolerance boundary.
17. **`tolerance=None` is the default** (as in the reference). It resolves to a data-driven recommendation from local
    memory, else 0.5, and the value and its source are always in `Verdict.metrics`.
18. **The tolerance band's systematic term uses calibration history only when the device resolved to live/snapshot
    data** (that needs internet anyway); built-in runs never trigger a network call from inside `verify_experiment`.

## Memory

19. **Memory is off by default** and lives in a SQLite file the caller names (`memory.enable(path)` or
    `PQV_MEMORY_DB`). Nothing is uploaded. While off, `record_*` are no-ops and readers say "memory disabled".
20. `source="unit_test"` rows are excluded from trust statistics (kept from the reference).

## Jobs

21. **Every submission goes through the verifier gate** (refused on BLOCK), for both providers. **DIFFERS:** the
    reference's IBM `submit_job` does not run `verify`; its IonQ path runs a self-check. One uniform gate is safer.
22. **Anything that is not a free simulator needs `confirm_real_hardware=True`** (also for IBM, which the reference
    does not require). Budget/quota is checked first; a recent calibration alert refuses unless
    `confirm_despite_drift_alert=True`.
23. **Nothing in the test suite can reach hardware**: service/provider handles are injectable and all job tests use
    mocks. No real job was submitted while building this.
24. The IonQ cost code keeps the large-angle `rzz` decomposition fix and both pricing data points.

## Reference-tool issues found (not fixed there; worked around here)

* `device_profile` selects `ORDER BY ts DESC LIMIT 1`, which can return the sparse queue-poll row (no calibration
  time, no coupling map). Here it prefers the latest row that has `last_calibration_dt`.
* `best_qubits_for_reproducibility(min_history=1)` raises `StatisticsError` (`statistics.stdev` needs 2 points).
  Here the history requirement is at least 2.
* `device_snapshots.coupling_map_edges` stores a count, not edges (see 7).
