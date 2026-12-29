# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Each release on GitHub has fuller notes.

## [Unreleased]

## [0.7.0] - 2026-12-28

### Added

- Structured Quantum I/O and Feasibility experiment targets, offline JSON
  round trips, package-level constructors and a two-service example.
- Pre-upload checks for Quantum I/O 0.9.0+ and Feasibility 0.3.0+ when
  submitting structured targets.

## [0.6.0] - 2026-12-27

### Added

- Structured initialization requests for restricted coefficients, CI and
  determinant expansions, operator actions, projected ground states and
  evolution. Supports single and batch preparation with service 0.5.0+.
- Local solver adapters, Qiskit and PennyLane integration, conversion
  diagnostics and an offline example. Existing vector inputs remain supported.

## [0.5.3] - 2026-12-08

No code changes. The documented circuit quotas now match those the service enforces.

### Changed

- README: the circuit quota for Simulator, and for a supplied evolution in
  Quantum I/O and Feasibility, is now 32,768 on Free (was 2,500) and 8,388,608 on
  Enterprise (was 25,000). Circuit Compressor stays at 10,000 / 100,000. The
  worked example is updated to match.
- Live licensing tests check the new limits; the Simulator QPY fixtures use
  multi-controlled X gates on up to eight qubits.
- `uv.lock` refreshed (development and test environments only; the package's
  dependency ranges are unchanged).

## [0.5.2] - 2026-12-02

### Changed

- `BatchPartialFailure`'s message now says to resubmit only the failed states
  (`[states[i] for i, _ in exc.failures]`) rather than retry the whole batch,
  and that with the same options they are likely to fail the same way. Code that
  doesn't catch the exception sees this in the traceback. A legacy
  `scipy.sparse.coo_matrix` batch cannot be indexed; use
  `states.tocsr()[[i for i, _ in exc.failures]]` (see the class docstring).

### Added

- `OptParams.partial_results` (default `False`) explicitly requests partial
  results on compatible multi-state QASM jobs (Q-Alchemy service 0.4.21 or
  later). Failed rows may contain null metrics; `BatchPartialFailure` continues
  to expose results and summaries. The SDK checks that the service supports the
  option before uploading anything, and raises `RuntimeError` if it does not.

## [0.5.1] - 2026-12-01

State preparation now rides out the platform's nightly maintenance instead of
failing the first submission it refuses, and the PennyLane integration works
with PennyLane 0.46. **One breaking change:** a state-preparation submission
that cannot connect raises `JobSubmissionError` instead of `ClientException`;
see *Changed*.

### Added

- `OptParams.job_submission_retry_timeout_sec` (default 1800). State preparation
  (`q_alchemy_as_qasm`, and the Qiskit and PennyLane integrations through it) now
  retries a job submission the service refuses for a while: HTTP 5xx or 429, a
  timeout, or a lost connection. Delays grow from 2 s to 60 s, and each retry
  logs a warning with its UTC time. Before this, one HTTP 500 during the platform's
  nightly maintenance ended a long-running program. On 2026-11-18 that maintenance
  blocked submissions for about 13 minutes, most of which hung rather than failed.
  Set it to `0` to fail at once, or `None` to retry without limit.
- `JobSubmissionError`, raised when submission still fails. It subclasses
  pinexq-client's `ApiException`, and its message states the UTC time, the HTTP status
  and the number of attempts.

### Changed

- **Breaking:** a state-preparation submission that cannot connect or times out
  (after retrying) now raises `JobSubmissionError`, a subclass of pinexq-client's
  `ApiException`, instead of pinexq-client's `ClientException`. A handler that
  catches `ClientException` around state preparation no longer catches it;
  catch `JobSubmissionError` or `ApiException` instead.
- State preparation retries only a submission that created no job. If the
  service created the job but the SDK could not read it back, it raises
  `JobSetupError` with the job's URL, as the other services have since 0.5.0,
  instead of submitting a second copy of a job that is already running.

### Fixed

- PennyLane: `QAlchemyStatePreparation` and `AmplitudeEmbedding` work with
  PennyLane 0.46, which removes the operator `id` argument (released so far only
  as a pre-release, which raised `TypeError` on construction). The `id` is passed
  on only to PennyLane versions that accept it; a non-`None` id given to a newer
  version is ignored with a warning.

## [0.5.0] - 2026-12-01

Aligns the SDK with the current Feasibility, Quantum I/O and state-preparation
services, adds typed result, diagnostics and provenance reporting, and reports
partially failed batches with the states that worked. **Contains breaking
changes**; see *Removed* and the entries marked **Breaking**.

Sparse states are now sent in the portable State JSON format, which needs a
state-preparation step of 0.4.9 or newer (the hosted service runs a newer
version). For an older deployment, set `OptParams(legacy_sparse_transport=True)`.

### Added

- `BatchPartialFailure`, raised by `q_alchemy_as_qasm_parallel_states`,
  `qiskit_batch_initialize` and `pennylane_batch_initialize` when some states of a
  batch cannot be prepared. Code that treats any failure as a failed batch keeps
  working; to keep the states that worked, catch it and read `results` (circuits,
  gates or quantum functions in input order, `None` for a failed state),
  `summaries`, and `failures` (`(index, status)` pairs, e.g. to resubmit only
  those states). Previously such a batch raised a `ValueError` without the
  results and left the job and its data on the platform. A batch job with failed
  states is now cleaned up like any other.
- `State` inputs to `q_alchemy_as_qasm`, `q_alchemy_as_qasm_parallel` and
  `q_alchemy_as_qasm_parallel_states`, including `State.sparse` for wide sparse
  states. `State` keeps a floating amplitude dtype (`float32`, `float64`,
  `complex64`, `complex128`; select one with `dtype=`), and preparation keeps it
  in transport; payloads without a dtype still read as `complex128`.
- `FeasibilityRequest(result_scope=ResultScope.ALL)` returns every retained
  computation report as typed `ComputationResult` entries via
  `FeasibilityReport.computation_results`. `require_computation_results()`
  raises `ResultScopeUnavailableError`, carrying the report, when the service
  did not apply the scope.
- Optional typed `PerformanceDiagnostics` and `PerformanceSpan` contracts on
  Feasibility and Quantum I/O reports (`report.performance`). Preserve worker
  timings through parsing and serialization, with support for older reports that
  omit timing fields. Documentation covers inclusive wall-time spans and saving
  complete reports separately from client round-trip measurements.
- Circuit-compression `diagnostics`, `effective_options` and
  `component_versions` on `CircuitCompressionSummary`, shown in the Quantum I/O
  and Feasibility text summaries. `ExperimentReport.circuit_complexity`.
- Provider-neutral execution receipts via `ExecutionResult.execution_provenance`
  and `FeasibilityReport.execution_attempts`, including QPU submissions when the
  selected computation is classical. Feasibility text summaries show provider IDs.
  Older reports remain readable without receipts or provider dependencies.

### Changed

- **Breaking:** sparse states are sent to state preparation as State JSON
  instead of sparse Parquet. This needs a state-preparation step of 0.4.9 or
  newer; `OptParams(legacy_sparse_transport=True)` keeps Parquet for older ones
  (it cannot represent 63 or more qubits). Dense NumPy and Parquet payloads are
  still accepted by the new step.
- **Breaking:** Feasibility evidence collection rejects a non-zero
  `sparse_epsilon` or `final_sparse_epsilon` in `sparse_config` (exact sparse
  references only; zero is still accepted), and `max_nnz` there: set the memory
  budget with `classical_resources.available_memory_bytes` instead. The default
  `sparse_config` is now empty.
- `QAlchemyBackend.run()` now starts the remote simulation in a background
  thread, like Aer. `QAlchemyJob.status()` reports `QUEUED`/`RUNNING`/`DONE`/
  `ERROR`, `result(timeout=...)` and `wait_for_final_state()` work, and a failed
  job is re-raised on every `result()` call instead of being resubmitted.
- **Breaking:** keyword overrides must name a real option: `q_alchemy_as_qasm*`,
  `SparseSimulator`, `QAlchemyBackend`/`QAlchemyProvider`, `QuantumIOService`
  and `FeasibilityService` raise `TypeError` for a misspelled option (e.g.
  `max_fidelity_los=`) instead of silently ignoring it. Passing simulator options
  together with an existing `SparseSimulator` also raises.
- `SparseSimulator` raises the new `PlanLookupError` when it cannot read the
  caller's plan (network error, HTTP error status, malformed response) instead
  of treating the failure as "no grants". Previously a transient failure was
  cached for the client's lifetime and silently moved enterprise callers to the
  standard tier (or produced a misleading `PermissionError` for
  `tier="enterprise"`). Failures are not cached; `tier="standard"` needs no lookup.
- Feasibility requests are checked before anything is uploaded: `Criterion`
  and `FeasibilityPolicy` accept string values (`"<="`, `"never"`) and reject
  unknown ones at construction, and NaN or infinity in a request (e.g. in
  `metadata`) raises `ValueError` instead of being sent. Quantum I/O and
  Feasibility uploads now use strict JSON.
- Single-state preparation rejects a length-1 vector (0 qubits), as it already
  did for a 0-qubit `State`.
- **Breaking:** `q_alchemy_as_qasm`, `q_alchemy_as_qasm_parallel` and each item given to
  `q_alchemy_as_qasm_parallel_states` must be a single state: shapes `(N,)`,
  `(1, N)` and `(N, 1)` are accepted, and a 2-D batch such as `(2, 4)` now raises
  `ValueError` instead of being flattened into one longer state.
- **Breaking:** higher runtime, build, development, and examples dependency
  minimums, including `pinexq-client>=2.7.0,<3`, `numpy>=2.4.6` (`>=2.5.5` on
  Python 3.12+), `pydantic>=2.14.3`, `pyarrow>=26.0.1` and `qiskit>=2.6.1`. Preserve Python 3.11–3.14 support with Python-specific
  NumPy, SciPy, and SciPy stubs requirements, the compatible PennyLane–Qiskit
  dependency set, and the seven-day release-age policy.
- Constrain Setuptools only for legacy IBM dependency metadata builds so optional
  quantum integrations resolve with current build tooling.

### Removed

- **Breaking:** `FeasibilityRequest(max_steps=...)`. The service ends an
  assessment by its own structure now; passing the argument raises `TypeError`.
  Stored request JSON that contains `max_steps` still loads, and the field is
  ignored.
- **Breaking:** the `FeasibilityPolicy` fields `classical_first` (it could
  only ever be `True`) and `dense_memory_utilization_fraction`. Stored policies
  that contain them still load.
- **Breaking:** `TomographyResult.state_fidelity`. The simulator no longer runs
  a Qiskit reference simulation to compare against; `purity` and `state` remain.

### Fixed

- SDK entry points no longer modify the params object passed in:
  `populate_opt_params`, `SparseSimulator` (so `QAlchemyProvider.get_backend(tier=...)`
  no longer changes the provider's shared settings), `QuantumIOService` and
  `FeasibilityService` now work on a copy.
- Reports from a newer service no longer make `result()` fail:
  `RecommendedCompute` and `FeasibilityStatus` keep values this SDK version does
  not know (e.g. `report.recommendation.compute.value == "hybrid"`); an unknown
  `result_scope` in a report reads as `None` (the value stays in `report.raw`)
  while requests still reject unknown scopes; `ExperimentReport` drops
  performance diagnostics it cannot read, with a `UserWarning`, instead of
  rejecting the whole report; and `FeasibilityReport.format_summary()` tolerates
  `null` for `accepted_regions`, `execution_provenance` and its submissions.
- A job that PineXQ created but the SDK could not read back is no longer
  mistaken for a job that was never created: the read-back is retried once,
  then the new `JobSetupError` (with `job_url`) is raised and the job's inputs
  are kept. Simulator uploads are deleted when no job was created
  (`remove_data=True`).
- `QAlchemyBackend.close()` (also a context manager) releases the HTTP client
  the backend created; `QAlchemyProvider.backends(name=...)` no longer opens a
  client for a name that does not match. `QuantumIOService` and
  `FeasibilityService` validate IBM credentials before opening a client.
- `FeasibilityJob.result()` reports invalid `computation_results` (e.g.
  duplicate result IDs) as `FeasibilityExecutionError`, keeping the job.
- `StateEstimateSummary.to_dict()` writes `target_infidelity` even when
  `target_fidelity` is unset, so it survives a round-trip.
- State preparation chooses the same storage type whether a state is dense or
  mostly zero: float16 is widened to float32, and longdouble/clongdouble become
  float64/complex128 (previously a mostly-zero float16 state failed).
- `QAlchemyBackend` results now carry Aer's `creg_sizes`/`qreg_sizes`/
  `global_phase` header fields, so counts and memory for circuits with several
  classical registers are split per register exactly as Aer does (`'10 1'`,
  or `'01 00'` after `measure_all()` on a circuit with a register) instead of
  one run-together key.
- PennyLane: `QAlchemyStatePreparation`, `AmplitudeEmbedding` and
  `pennylane_batch_initialize` accept `opt_params` as a dict, and no longer append
  `Source=PennyLane-Integration` to the caller's `OptParams.job_tags` on every
  construction (the tag is now present exactly once on a private copy).
- `ExecutionPlan` given `q_alchemy.CircuitCompressionConfig` (the Feasibility
  variant, enabled by default) now stores the Quantum I/O type, so the plan
  round-trips, and warns when that silently enables compression. Use
  `q_alchemy.quantum_io.CircuitCompressionConfig` for plans.
- Removed an unreachable `return ops_list` (undefined name) and a no-op
  `tocoo()` call in the PennyLane integration, unused imports in the Feasibility
  and Quantum I/O modules, and an unused parameter of an internal
  initialization helper. `q_alchemy.quantum_io` now imports the performance and
  compression types from their defining modules; its exports are unchanged.
- Read MNIST digit labels as strings in the data-upload test fixture, avoiding
  scikit-learn's string-only category cleanup on pandas-inferred integer labels.
- Isolate live initialization cleanup subcases with fresh uploads so a job
  preserved after a timeout cannot keep another subcase's input data in use.
- README: the compact sparse reconstruction example pinned Quantum I/O
  `step_version="0.8.0"`, which was never deployed, so it failed to find the step.
  It now uses the default version discovery. The other version-pinning examples
  use a placeholder instead of a version that will be retired.
- README: the same section credited the feature to SDK 0.5.0, the working version
  number before the release was renumbered; it shipped in 0.4.0.

## [0.4.0] - 2026-10-08

Adds three hosted services (Quantum I/O, feasibility analysis and circuit compression)
and moves state preparation to the current Q-Alchemy service. **Contains breaking
changes**; see *Removed* and *Changed*. SDK 0.3.1 keeps working against the current
state-preparation service, so you can upgrade when convenient.

### Added

- `QuantumIOService`. Runs a `QuantumExperiment` (prepare a state, evolve it, measure)
  on an ideal simulator, a noisy backend simulator or IBM quantum hardware, and returns
  a typed `ExperimentReport`. Also includes a preflight check, compact sparse
  reconstruction, optional compression of the experiment circuit, and
  `include_quantum_circuits=True` to return the logical circuit as
  `report.quantum_circuit`. Hardware runs need `IBM_QUANTUM_TOKEN`; without it, noisy
  runs use Aer.
- `FeasibilityService`. Sends a `QuantumExperiment` and a `FeasibilityRequest` and
  returns a `FeasibilityReport`: whether the workload is better run classically or on a
  quantum target, with the evidence and a recommendation.
- `CircuitCompressionService`. Compresses a Qiskit circuit, an SDK `Circuit` or a
  `quantum-circuit` envelope. Returns the compressed circuit with metrics, the regions
  that were accepted, and a statement of what "exact" means for the result.
- `step_version` on each new service, to pin a deployed step version.
- A `visualization` extra, which installs `q-alchemy-visualization`.
- Recoverable initialization failures. If waiting, downloading or validating fails in a
  way that can be retried, the job and its data are kept. The exception carries
  `initialization_job` (and `initialization_job_url`), so you can retry with `run_job`.

### Changed

- **Breaking:** under `AUTO`, `basis_gates` on `OptParams` now also decides how
  candidate circuits are compared, not only which gate set the returned circuit uses.
  Don't also set it in `extra_kwargs`.
- **Breaking:** the default `AUTO` cost function is now `"two_qubit_then_depth"` (it was
  `"cx_then_depth"`). Pass `extra_kwargs={"cost_function": "cx_then_depth"}` to keep the
  old ranking.
- **Breaking:** higher minimum versions: `numpy>=2.0`, `pydantic>=2.13.4`,
  `qiskit>=2.3`, `pennylane>=0.45.1`, `pennylane-qiskit>=0.45.0`, and
  `pinexq-client>=2.1,<3` (PineXQ JobManagement API 10).
- States are sent inline when the serialized payload is at most 1 MiB, and uploaded
  otherwise. The cut-off used to be 16 qubits. Sparse states are sent sparse.
- Initialization results and compression reports are checked before cleanup. A cleanup
  error no longer discards a successful result.
- API keys are hidden from the `repr()` of parameter objects.
- Step lookups are cached per client instead of process-wide.

### Removed

- **Breaking:** `InitializationMethods.SWAP_PIVOT` and
  `InitializationMethods.BAA_LOW_RANK`.
- **Breaking:** the `OptParams` fields `isometry_scheme` and `unitary_scheme`. They were
  never sent to the service.
- The filter that silenced pinexq-client's version-mismatch warning, and the
  `Q_ALCHEMY_API_VERSION_WARNING` variable that turned the warning back on.

### Fixed

- `from_name` picks the newest released step version. It used to discard its own sort
  and take whichever version the API listed first (#62).

## [0.3.1] - 2026-09-23

### Added

- README section *Advanced options*: the `OptParams` fields, and the `extra_kwargs` keys
  each initialization method accepts (#58).

### Fixed

- With `remove_data=True` (the default), jobs, their outputs and their uploads are
  deleted, including for batch jobs, research functions, simulator QPY uploads and
  failed jobs (#59). A cleanup error no longer hides the reason a job failed.
- Docstrings no longer document options that are never sent.

## [0.3.0] - 2026-08-03

### Added

- `SparseSimulator`, a client for the hosted sparse state-vector simulator: `counts()`,
  `sparse_statevector()` and `tomography()`, taking a `QuantumCircuit` or an
  OpenQASM 2 string.
- `QAlchemyBackend` (a Qiskit `BackendV2`) and `QAlchemyProvider`. The backend also works
  as a PennyLane device through `qml.device("qiskit.remote", backend=...)`.
- Simulator tiers. `tier="standard"` is always available. `tier="enterprise"` without
  the plan raises `PermissionError` before any job is created.

### Changed

- pinexq-client's version-mismatch warning is silenced. Set
  `Q_ALCHEMY_API_VERSION_WARNING=1` to see it again.
- `numpy` and `scipy` are declared as runtime dependencies.

### Fixed

- A processing step that isn't registered now raises a clear error naming the endpoint,
  instead of an `AttributeError`.

## [0.2.27] - 2026-08-02

### Changed

- First release published through GitHub Actions with PyPI trusted publishing.
- Python 3.11 to 3.14 supported.
- Integration tests check the requested fidelity budget instead of near-exact output
  (#53).
- Reworked example notebooks (#50). The README uses `uv` for setup.

[Unreleased]: https://github.com/data-cybernetics/q-alchemy-sdk-py/compare/v0.7.0...HEAD
[0.7.0]: https://github.com/data-cybernetics/q-alchemy-sdk-py/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/data-cybernetics/q-alchemy-sdk-py/compare/v0.5.3...v0.6.0
[0.5.3]: https://github.com/data-cybernetics/q-alchemy-sdk-py/compare/v0.5.2...v0.5.3
[0.5.2]: https://github.com/data-cybernetics/q-alchemy-sdk-py/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/data-cybernetics/q-alchemy-sdk-py/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/data-cybernetics/q-alchemy-sdk-py/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/data-cybernetics/q-alchemy-sdk-py/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/data-cybernetics/q-alchemy-sdk-py/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/data-cybernetics/q-alchemy-sdk-py/compare/v0.2.27...v0.3.0
[0.2.27]: https://github.com/data-cybernetics/q-alchemy-sdk-py/releases/tag/v0.2.27
