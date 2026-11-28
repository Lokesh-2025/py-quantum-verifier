# Decisions

Judgment calls made while bringing this library to functional parity with the reference tool
(`~/quantum-verifier`), each with the reason. Intentional differences are marked **DIFFERS**.

## Scope

1. **The brief said "all milestones below" but no milestone list reached me** (only the M1–M5 headings in the
   second copy of the brief). I treated M1–M5 as written and derived the rest from the reference tool's README
   tool list (53 tools).
2. **Not ported** (research-specific or server-specific; listed so nobody assumes they exist):
   `job_analytics`, `run_hybrid_reduction_loop`, `run_parallel_rail_search`, the tool-invocation telemetry table of
   the reference server, and the `use_ibm_token` request-scoped override (a server concern; a library caller just
   sets the environment variable). *(As of 0.2.0 on `feat/extras`, `start_repro_experiment`, `repro_score`,
   `audit_calibration_telemetry`, `ionq_devices` and `ionq_compare_devices` ARE ported; see decisions 25-38.)*
   Ported as equivalents: everything else, including `route_job`, `queue_status`, `get_device_details`,
   `ionq_preflight`, `cancel_job`, `list_jobs`.

## Data sources

3. **Presets are always built-in in `auto` mode.** `"ibm-heron"`, `"ionq-forte-1"`, `"ideal"` never touch the
   network unless `source=` is passed explicitly. This keeps the original offline API (and its tests) unchanged.
   Real names (`ibm_fez`, `qpu.forte-1`, `forte-1`) go through live > snapshot > built-in.
4. **The freshness limit (default now 6 h, see 29) is measured on when the snapshot was *polled*, not on the vendor calibration
   time.** IBM recalibrates about daily, so the vendor timestamp is almost always older than 2 h even for a
   perfectly fresh poll. Both are reported (`fetched_at`, `calibration_measured_at`), plus the exact age.
   **Finding:** the public collector currently runs about every 9 hours (runs at 03:54, 13:24, 22:27 UTC on
   2026-11-27), so with the old 2 h limit `auto` mostly fell through to built-in numbers (6 h is better, still not perfect).
   `max_age_hours` is a parameter everywhere. The real fix is a more frequent collector.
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
9. **`best_qubits` etc. use the same freshness rule** (default 6 h) for consistency; pass `max_age_hours`.
10. **IonQ live is read-only** (`/backends` + the characterization URL). The IonQ live parsing could not be
    verified against the real API when first written; it has since been verified live (see 38, 39). *(Superseded in part by 26: with a key
    the noisy simulation now runs on IonQ's free cloud simulator, like the reference.)*

## Verdict logic

11. **Gate synthesis limits:** total 20x, two-qubit 1.5x (tunable native `zz`) / 2.5x (fixed-angle `cz`/`cx`/`ecr`),
    as specified. Gate counting follows the reference: every gate except measure/barrier counts, `rz` included
    (the earlier version of this library excluded `rz` as virtual; removed for parity).
12. **IonQ native gate set.** *(Changed on `feat/extras`, see 27.)* With `qiskit-ionq` installed the real
    `gpi/gpi2/zz` set is used and counts match the reference. Without it the built-in `rz/sx/x/zz` model is used
    (counts in model units, same two-qubit count) and every result says so. **DIFFERS** only in the no-library case.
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


## Extras (branch `feat/extras`)

25. **Ported:** `start_repro_experiment`, `repro_score`, `audit_calibration_telemetry`, `ionq_devices`,
    `ionq_compare_devices`, plus an IonQ ranking inside `find_optimal_backend` (`ionq_device_ranking`, and the chosen
    device's rank among IonQ's QPUs; it can be switched off with `compare_ionq_devices=False`).
26. **IonQ simulation target.** For real IonQ device names (`qpu.forte-1`, ...) with `IONQ_API_KEY` +
    `qiskit-ionq` + internet, noisy simulation runs on IonQ's free **cloud simulator** with the device's named noise
    model, like the reference. Otherwise the local Aer model runs. Every result reports `simulator`
    (`ionq-cloud-simulator` / `local-aer`) and, when it fell back, why. `source="live"` makes the cloud simulator
    **required** (raises `SourceUnavailable`); `"auto"` falls back; `"snapshot"`/`"builtin"` always use local Aer.
    Named presets (`ionq-forte-1`) never use the cloud (they are "built-in typical numbers" by definition).
    The module can only ever address the backend `ionq_simulator`, never a QPU. Verified live by the author on 2026-11-28 (see 38); the unit tests use mocks.
    Caveat: with the cloud simulator the noise comes from IonQ's named model, not from the calibration numbers shown.
27. **Real IonQ native gates when available.** With `qiskit-ionq` installed, IonQ devices compile onto its real
    `gateset="native"` target (`gpi`, `gpi2`, `zz`), so counts match the reference. Without it, the built-in model is
    used and the result says so (`gate_set` in `Verdict.metrics`, install hint in the note). `PQV_IONQ_NATIVE=model`
    forces the model. The rzz->zz rule is applied by rewriting the circuit (not by registering into Qiskit's global
    equivalence library as the reference does), so this library never changes global Qiskit state. The unpatched
    compiler emulation (`direct_rzz=False`) now runs the *real* transpiler on the `cx`-expanded circuit; it gives
    2 `zz` + 33 single-qubit gates for one `rzz` (qiskit-ionq 1.1.1), where older docs here said 27.
    `qiskit-ionq` was already in the `[live]` extra.
28. **Presets use the real gate set too** (when installed), so `ionq-forte-1` counts are vendor-style as well.
    Parity rerun: 61/61 verdicts and block categories agree, and the IonQ native gate counts (total and two-qubit) are
    identical to the reference's on all 22 IonQ circuits. The benchmark table is unchanged.
29. **Default `max_age_hours` is 6** (was 2) in every function; the parameter remains (`max_age_hours=2` works).
    Every calibration label and `Verdict.calibration` now states the exact data age (`data_age_hours`, polled time and
    vendor-measured time). Measured on *poll* time (decision 4).
30. **`.env` is loaded** with python-dotenv (a core dependency) from the current directory or a parent, and
    **never overrides** variables already in the environment. Credentials, `TURSO_*` overrides and `PQV_MEMORY_DB` are
    all read this way. `PQV_NO_DOTENV=1` turns it off; the tests set it so a developer's real `.env` is never read.
31. **Repro experiments are verifier-gated like `submit_job`**: BLOCK refuses, real hardware needs
    `confirm_real_hardware=True`, and quota/budget is checked for **all N runs** up front (the reference checks nothing
    and IBM-only). Works for IBM and IonQ (free IonQ simulator needs no confirmation).
32. **Repro storage.** The reference writes to its own database. Here the experiment lives in the opt-in memory file;
    if memory is off, jobs are still submitted and `job_ids` are returned (with a note), and `repro_score(job_ids=...,
    provider=...)` works statelessly. An `experiment_id` needs memory (`ValueError` otherwise).
33. **Repro score is the reference formula** (1 - mean KL divergence from the mean distribution / 0.5; RELIABLE >= 0.9,
    MARGINAL >= 0.7). *Reference quirk, mirrored:* the reference records one calibration epoch for all runs of an
    experiment, so its `calibration_drifted_between_runs` flag cannot fire for runs submitted together; same here
    (the epoch is the vendor calibration time in force at submission).
34. **Telemetry audit** is the reference's four checks verbatim (frozen values, round placeholders, T2 > 2*T1,
    per-qubit copy-paste). It needs the snapshot database and raises `HistoryUnavailable` offline. The result also
    states the age of the newest reading it audited.
35. **IonQ device list** works with a key (live) or without (the snapshot database's `ionq_extras`), reports its
    source and data age, and `source="live"` raises if unavailable. The snapshot version has no qubit counts (the
    table has none).
36. **Tests can no longer reach the network by accident**: `requests` is blocked in the default test run.
37. **Package metadata:** `LICENSE` is the standard MIT text (the earlier single-long-line version is what made GitHub
    show "Other"); SPDX `license = "MIT"`, classifiers, keywords and URLs completed. Author: Lokesh Pullakandam only.
38. **Verification status.** *Verified against the real services on 2026-11-28 (live run with real keys, by the
    author):* IonQ live characterization (`qpu.forte-1`, `qpu.forte-enterprise-1`, `source="live"`), the IonQ
    cloud-simulator call, `ionq_devices` live, the IonQ `/projects` budget response (limit / used / remaining), and on
    IBM live `best_qubits`, `best_connected_qubits` and `verify_experiment` on `ibm_fez`. *Still unverified:* the live
    IBM job paths (submit / status / results / cancel / list), real IonQ job submission, the CUDA-Q cross-check, and
    `.env` loading beyond the unit tests. Those remain mock-tested only (or untested).

## IonQ live fixes and `best_connected_qubits`

39. **Bug (found in a live test with real keys): wrong IonQ characterization URL.** `_live_ionq` built
    `https://api.ionq.co` + `characterization_url`, but IonQ returns a relative path (`/characterizations/<id>`) and
    needs the version prefix; without it the API answers 401 and `source="live"` for IonQ always raised "returned no
    characterization data". Fixed through one helper, `sources.ionq_url()`: absolute URLs are used as given, relative
    paths get `https://api.ionq.co/v0.3`. Every IonQ request now goes through it (backends, characterization, projects,
    device list/compare); a test fails if any address lacks `/v0.3/`. The device list and compare already prefixed
    correctly; `_live_ionq` was the only broken call site.
40. **A failed characterization request is now reported as such** (`SourceUnavailable: ...characterization request
    failed...` with the HTTP error) instead of being swallowed into "no characterization data", which hid the 401.
    `ionq_compare_devices` records a per-device `characterization_error` rather than silently leaving fidelities empty.
41. **The characterization `date` accepts epoch seconds or an ISO string** (the code assumed epoch only; the real shape
    of that field was only partly known).
42. **Re-checked against the real shapes** (`/backends`: `backend`, `status`, `qubits`, `characterization_url`,
    `average_queue_time`; characterization: `date`, `fidelity.{1q,2q,spam}.mean`, `timing`): the field names used by
    `_live_ionq`, `ionq_devices`, `ionq_compare_devices`, `ionq_account_check` and the cloud-simulator path match. The
    `/projects` response (`quotaLimit`, `quotaUsage`, `allowedTargets`) was later confirmed against the real service
    (see 38). The unit tests use these shapes with a fake API that returns 401 for any address without `/v0.3`.
43. **`best_connected_qubits(device, n)`**: best *connected* group of `n` qubits. "Links used inside the group" is
    defined as the `n - 1` links of the minimum spanning tree of the links inside the group (what a circuit over the
    group needs), not every link, so denser groups are not penalised for having extra, unused links. Score = sum of
    readout errors + those links' two-qubit errors (undirected; the lower of the two directions). Search is a beam search
    (width 24), so it returns the best group found, not a proof of the optimum; links without error data are not used.
    IBM-style per-qubit data only (live or snapshot); otherwise `SourceUnavailable`, like `best_qubits`.
44. **`best_qubits` is unchanged except its connectivity warning**, which now points to `best_connected_qubits`. The
    old warning counted directed links, so a scattered group could slip past it; it now checks whether the group is
    actually connected.
45. **Read-only live test** `tests/test_live_readonly.py` (marker `live`, needs `PQV_RUN_LIVE=1` and your own
    `IONQ_API_KEY`): reads an available QPU's calibration with `source="live"`, ranks devices, and runs one circuit on
    IonQ's cloud *simulator*. It never submits to a QPU and writes nothing. It was not run by me (no key here); the author's own live run on
    2026-11-28 passed (see 38).
46. **`best_connected_qubits` excludes dead couplers.** A two-qubit gate error >= 0.5 (IBM reports 1.0 for an unusable
    coupler) is never searched and never in the spanning tree (`DEAD_COUPLER_ERROR = 0.5`); a link is dead only if no
    direction is usable. The excluded links are listed in `dead_couplers_excluded`. If the only link joining two
    qubits is dead, no group spans it (`SourceUnavailable`). `best_qubits` numbers are unchanged (it already takes
    each qubit's *best* link, so a dead one cannot win).
47. **Mixed-calibration snapshots are flagged, numbers untouched.** In snapshot mode the per-qubit readout rows and the
    pair rows are stored separately and can come from different calibrations (13 h apart on `ibm_fez` in a real
    measurement). The snapshot now records each part's own vendor time (`readout_measured_at`, `pair_measured_at`);
    when they differ by more than 1 hour, `calibration["consistency_note"]` says the data come from different
    calibrations X hours apart and that live data is more consistent. It appears on every result carrying calibration
    info (`best_qubits`, `best_connected_qubits`, `best_qubits_for_reproducibility`, `verify_experiment`, ...). No value
    is changed. Live data never triggers it.
