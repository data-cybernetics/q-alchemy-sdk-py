# Q-Alchemy Python SDK

This is the Python SDK for using the data cybernetics [Q-Alchemy](https://www.q-alchemy.com) API.
It provides state preparation, hosted sparse simulation, circuit compression, feasibility
assessment, and provider-neutral Quantum I/O execution through PineXQ. The state-preparation API helps quantum computing researchers put
classical data into a quantum computer (the loading/encoding problem, sometimes described as a
form of QRAM).

Under the hood, Q-Alchemy runs on [PineXQ](https://pinexq.net), the hypermedia (Siren) API platform of
[data cybernetics](https://www.data-cybernetics.com). You do not need to know anything about it to use this
SDK; if you want to work with the API directly, see the [PineXQ documentation](https://pinexq.net/docs/).

## Installation

The SDK is published on PyPI, so you can install it with pip (or poetry, uv, pdm, ...):

```bash
pip install q-alchemy-sdk-py
# or
uv add q-alchemy-sdk-py
# or
pdm add q-alchemy-sdk-py
```

If you want to use the qiskit-integration, please use
```bash
pip install q-alchemy-sdk-py[qiskit]
```

And if you want the PennyLane-integration, please use
```bash
pip install q-alchemy-sdk-py[pennylane]
```

To install both integrations in one environment, run
```bash
pip install "q-alchemy-sdk-py[qiskit,pennylane]"
```

For the general examples, install the `examples` extra.
```bash
pip install q-alchemy-sdk-py[examples]
```

The SDK supports Python 3.11 through 3.14. We use
[uv](https://docs.astral.sh/uv/). To install after cloning, run:

```bash
uv sync --locked
```

Dependency requirements are defined in [pyproject.toml](pyproject.toml).
The SDK requires `pinexq-client>=2.7.0,<3`. The client checks its API protocol
major/minor against the server and warns when they differ; the SDK preserves
these warnings. Client package versions and API protocol versions are separate.
This client recognizes the server's `TenantId` and `IsMaterialized` fields.
API-version and schema warnings are no longer suppressed by the SDK; a future
mismatch remains visible. `Q_ALCHEMY_API_VERSION_WARNING` is no longer needed.

NumPy, SciPy, and SciPy stubs use Python-specific minimum versions so Python 3.11
remains supported alongside Python 3.12–3.14. The PennyLane–Qiskit plugin also
constrains compatible Qiskit, Aer, and IBM Runtime releases. Dependency minimums
respect these constraints and the existing seven-day release-age policy.
uv supplies `setuptools<82` only when building legacy IBM dependency metadata;
this compatibility setting does not add Setuptools to the SDK runtime.

To run the general examples from a checkout, install the locked `examples` extra.

```bash
uv sync --locked --extra examples
```

### Run examples with both integrations

Run this command from the repository root to open the examples in one
environment with Qiskit, PennyLane, Jupyter, PyTorch, and visualization support.

```bash
uv run --locked --no-dev --all-extras jupyter notebook
```

Set `Q_ALCHEMY_API_KEY` in your environment or in the repository's `.env` file.
For the `qiskit.remote` demo, use the same command with
`python examples/qiskit_backend.py` in place of `jupyter notebook`.

## Request licensing

Calculate your request's **state score**, **circuit score**, or both, then compare
with this table. Limits are inclusive: a score equal to the limit is allowed.

| Request workload | Free limit | Enterprise limit |
|---|---:|---:|
| Target state: Preparation (including entanglement), Quantum I/O, Feasibility | 49,152 | 20,971,520 |
| Circuit: Simulator, or supplied evolution in Quantum I/O / Feasibility | 32,768 | 8,388,608 |
| Circuit: Circuit Compressor | 10,000 | 100,000 |

If every applicable score fits Free, the request fits Free. Otherwise, it requires
Enterprise if every score fits Enterprise. A score above the Enterprise limit
exceeds both plans. For Quantum I/O and Feasibility requests containing both a
target state and an evolution circuit, **both scores must fit your plan**. Without
a target state, there is no target-state score to calculate.

### State score

**State score = number of logical qubits × number of nonzero amplitudes.**

Count nonzero amplitudes in the dtype you submit, after adding together any
entries with the same basis index. Ignore exact zeros, including entries that
cancel to zero. Tiny nonzero amplitudes still count. Dense and sparse
representations of the same state have the same score.

| Example state | Calculation | Required plan |
|---|---:|---|
| Dense 12-qubit state, all amplitudes nonzero | `12 × 4,096 = 49,152` | Free |
| Sparse 72-qubit state, 2 nonzero amplitudes | `72 × 2 = 144` | Free |
| Sparse 72-qubit state, 10,000 nonzero amplitudes | `72 × 10,000 = 720,000` | Enterprise |

For a dense state with every amplitude nonzero, the score is `n × 2**n`, where
`n` is the number of qubits.
For preparation batches, calculate each state's score separately; Free also
allows at most **100 states per service job**.

### Circuit score

**Circuit score = sum of the weights of the submitted gates and operations.**

The following gates have weight equal to the number of qubits they act on:

| Gate names | Weight per gate |
|---|---:|
| `u`, `p`, `rx`, `ry`, `rz`, `x`, `y`, `z`, `h` | 1 |
| `cx`, `cy`, `cz`, `rzz`, `swap` | 2 |
| `ccx`, `cswap` | 3 |

Other atomic gates, such as a unitary or multi-controlled X gate, have weight
**`4**(q - 1)`**, where `q` is the number of qubits the gate acts on, including
controls:

| Qubits per other atomic gate | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| Weight per gate | 1 | 4 | 16 | 64 |

For a custom gate with an explicit body, count the operations inside its body
**each time the gate is used**, including nested custom gates. Each measurement
or reset adds 1 per qubit. Barriers, delays, and global phase add 0. An open
control (a control on zero) on a listed gate adds 2 for each open control.
Qiskit's `initialize` costs `4**(q - 1) + q`, including its resets.

For example, **1,000 H + 500 CX + 100 CCX** scores:

```text
1,000 × 1 + 500 × 2 + 100 × 3 = 2,300
```

That fits Free for all circuit services. A score of **20,000** fits Free for Simulator and supplied evolution.
Circuit Compressor requires Enterprise for that score.

Count the circuit **as submitted, before optimization**; cancelling gates still
count. Serialization can change the operations: an RZZ sent in QPY scores 2,
while its QASM expansion into CX–RZ–CX scores 5. See the
[detailed circuit rules](docs/licensing_tests.md#circuit-cases) for supported forms.

These limits apply to services with workload licensing. The service checks your
subscription and reports the circuit score and allowance; the SDK does not enforce
a separate licensing policy. Passing a license check does not guarantee that a
request fits the algorithm's technical resource limits. See
[live licensing tests](docs/licensing_tests.md) to verify a deployment.

## Usage

There are examples under the `/examples` folder, but for those that are eager to find out, here it is.
First, you will want to get an API key from the [Q-Alchemy Portal](https://portal.q-alchemy.com/). You 
need to sign up for this, sorry, but this is necessary. Once you have the API key (free of charge of course)
you can test it!

### Direct Example

```python
import numpy as np
import os
from sklearn.datasets import fetch_openml

from q_alchemy.initialize import q_alchemy_as_qasm

mnist = fetch_openml(
    'mnist_784', version=1, parser="pandas",
    read_csv_kwargs={"dtype": {784: "str"}},  # Column 784 contains the digit labels.
)

zero: np.ndarray = mnist.data[mnist.target == "0"].iloc[0].to_numpy()
filler = np.empty(2 ** 10 - zero.shape[0])
filler.fill(0)

zero = np.hstack([zero, filler])
zero = zero / np.linalg.norm(zero)

qasm, summary = q_alchemy_as_qasm(zero, max_fidelity_loss=0.2, 
    api_key=os.environ["Q_ALCHEMY_API_KEY"], return_summary=True)
print(summary)
```

### Structured state preparation

Supply a state in the form your calculation already produces. The SDK sends a
compact JSON request. The service converts it to sparse amplitudes and builds
the initialization circuit. These examples require the preparation service
version 0.5.0 or later and a configured `Q_ALCHEMY_API_KEY`.

For coefficients in a solver's own order, pair each coefficient with its
computational basis index. This example prepares `0.6 |101⟩ + 0.8i |010⟩`.

```python
from q_alchemy.initialize import ExplicitSubspace, SubspaceState, q_alchemy_as_qasm

state = SubspaceState([0.6, 0.8j], ExplicitSubspace(3, [5, 2]))
qasm, summary = q_alchemy_as_qasm(state, return_summary=True)
print(qasm, summary["conversion"])
```

For a weighted Pauli sum, specify the reference state explicitly. The following
action prepares `(|000⟩ + i |011⟩) / √2` without building the operator matrix.

```python
from q_alchemy.initialize import OperatorState, q_alchemy_as_qasm

state = OperatorState({"I": 1, "0X1X": 1j}, "000", normalize=True)
qasm = q_alchemy_as_qasm(state, max_fidelity_loss=1e-3)
```

You can also send determinants, CI coefficients, fermionic ladder products,
a projected ground state, or a projected evolution of a reference state.
See the [structured input guide](docs/structured-state-preparation.md) for
basis ordering, conversion losses, resource limits and batching.
Run [the example](examples/structured_state_preparation.py) without arguments
to inspect request sizes offline. Add `--submit` to run the two service jobs.


### Qiskit Example

```python
import numpy as np
from sklearn.datasets import fetch_openml
import os

from q_alchemy.qiskit_integration import QAlchemyInitialize, OptParams

mnist = fetch_openml(
    'mnist_784', version=1, parser="pandas",
    read_csv_kwargs={"dtype": {784: "str"}},  # Column 784 contains the digit labels.
)

zero: np.ndarray = mnist.data[mnist.target == "0"].iloc[0].to_numpy()
filler = np.empty(2 ** 10 - zero.shape[0])
filler.fill(0)

zero = np.hstack([zero, filler])
zero = zero / np.linalg.norm(zero)

instr = QAlchemyInitialize(
    params=zero.tolist(),
    opt_params=OptParams(
        max_fidelity_loss=0.1,
        basis_gates=["id", "rx", "ry", "rz", "cx"],
        api_key=os.environ["Q_ALCHEMY_API_KEY"]
    )
)
instr.definition.draw(fold=-1)
```

### PennyLane Example

Follow the [example setup with both integrations](#run-examples-with-both-integrations) for these snippets.

```python
import numpy as np
import pennylane as qml
from sklearn.datasets import fetch_openml
import os

from q_alchemy.pennylane_integration import QAlchemyStatePreparation, OptParams

mnist = fetch_openml(
    'mnist_784', version=1, parser="pandas",
    read_csv_kwargs={"dtype": {784: "str"}},  # Column 784 contains the digit labels.
)

zero: np.ndarray = mnist.data[mnist.target == "0"].iloc[0].to_numpy()
filler = np.empty(2 ** 10 - zero.shape[0])
filler.fill(0)

zero = np.hstack([zero, filler])
zero = zero / np.linalg.norm(zero)

dev = qml.device('lightning.qubit', wires=10)

@qml.qnode(dev)
def circuit(state=None):
    QAlchemyStatePreparation(
        state,
        wires=range(10),
        opt_params=OptParams(
            max_fidelity_loss=0.1,
            basis_gates=["id", "rx", "ry", "rz", "cx"],
            api_key=os.environ["Q_ALCHEMY_API_KEY"]
        )
    )
    return qml.state()

print(qml.draw(circuit, level="device", max_length=100)(zero.tolist()))
```

### Broadcasting with PennyLane

PennyLane provides native support for *broadcasting*, which allows quantum nodes to process batches of inputs efficiently. This is particularly useful in machine learning applications where inputs often come in batches. When broadcasting is used in conjunction with Q-Alchemy, each state in the batch is individually prepared using Q-Alchemy's circuit synthesis capabilities.

> ⚠️ **Note:** For simulators or backends that support native state initialization using the `StatePrep` gate—such as `default.qubit`, and `lightning.qubit`—the state vector is injected directly without any decomposition into quantum gates. In this case, Q-Alchemy is not used. This behavior is ideal for rapid prototyping and testing. Switching to a hardware backend (or one without native state prep) will automatically invoke Q-Alchemy for state preparation.

#### Broadcasting Example

```python
import numpy as np
import pennylane as qml
import os
import torch

from q_alchemy.pennylane_integration import AmplitudeEmbedding, OptParams
from sklearn.datasets import make_moons

# Sample data
X, _ = make_moons(n_samples=5, noise=0.1)
X = X / np.linalg.norm(X, axis=1, keepdims=True)  # Normalize each row for amplitude embedding

# Create PennyLane device
dev = qml.device("qiskit.aer", wires=1)

@qml.qnode(dev, interface="torch")
def circuit(x):
    AmplitudeEmbedding(
        x,
        wires=[0],
        opt_params=OptParams(
            max_fidelity_loss=0.0,
            api_key=os.environ["Q_ALCHEMY_API_KEY"]
        )
    )
    return qml.expval(qml.PauliZ(0))

# Run the circuit on a batch of inputs
X_tensor = torch.tensor(X, dtype=torch.float64)
print(qml.draw(circuit, level="device", max_length=100)(X_tensor))
```

This example demonstrates how batched data can be processed using broadcasting with `AmplitudeEmbedding`, and how Q-Alchemy is triggered on simulators like `qiskit.aer`. When moving to real hardware or gate-based backends that lack `StatePrep` gate, Q-Alchemy will transparently handle the state preparation.

### Advanced options

Every entry point (`q_alchemy_as_qasm`, `QAlchemyInitialize`,
`QAlchemyStatePreparation`, `AmplitudeEmbedding`) takes its settings as an
`OptParams` object, or as a plain dict with the same keys. `q_alchemy_as_qasm`
also accepts them as keyword arguments. `q_alchemy_as_qasm` and the parallel
preparation functions also accept the existing `State.sparse(...)` object. Legacy
list, NumPy and SciPy inputs remain supported; Qiskit wrappers accept `Statevector`.

Dense inputs are checked for sparsity once before serialization. The SDK uses
QTucker's blockwise, early-exit density rule: a vector is sent as sparse when its
number of nonzero amplitudes is at most `ceil(0.1 * vector_length)`. Unlike
QTucker's numerical thresholding, the transport check counts exact nonzeros and
never discards tiny amplitudes or renormalizes the state. This keeps transport
lossless and leaves the approximation budget with QTucker.

- Dense vectors use NumPy `.npy` serialization (`numpy_load` for inline input).
- Sparse vectors use the existing Quantum I/O `State.sparse(...)` JSON wire
  format: explicit `num_qubits`, decimal-string basis indices, and `[real, imag]`
  amplitudes. `State.sparse(...)` inputs go directly to serialization without a
  SciPy conversion, including indices above 64 bits. SciPy inputs skip the density
  check, combine duplicate coordinates and remove exact zeros before serialization.
  Zero states and nonfinite sparse amplitudes are rejected before submission.
- Structured recipes travel as versioned JSON. The service evaluates the recipe
  and checks the resolved sparse state before circuit synthesis.
- Mixed batches are split into groups by representation and storage dtype.
  Returned circuits and summaries follow the original input order. Each job uses
  the usual cleanup policy and timeout. If a group fails, the call raises.
  Uniform batches still use one job; parallel option sets share one serialization.

Sparse JSON requires a preparation adapter that supports the State wire format.
For adapters without that support, set
`OptParams(legacy_sparse_transport=True)` to retain sparse Parquet transport;
that format cannot represent 63 or more qubits. Existing NumPy and Parquet files
remain accepted by the new adapter. No private QTucker dependency is added to the SDK.

The adapter decodes sparse JSON once and packs one row into QTucker's unsigned
64-bit words at dispatch, without SciPy, Arrow or dense-state conversions.

The fields you are most likely to touch:

| Field | Default | Meaning |
|---|---|---|
| `max_fidelity_loss` | `0.0` | How much fidelity you are willing to give up for a shallower circuit. `0.0` asks for an exact preparation. |
| `basis_gates` | `["u", "cx"]` | Gate names used to transpile the returned circuit for all three methods; under `AUTO`, also used to compare candidates. |
| `api_key` | `$Q_ALCHEMY_API_KEY` | Your Q-Alchemy API key. Keep it safe! |
| `initialization_method` | `InitializationMethods.AUTO` | Which algorithm builds the circuit (see below). |
| `extra_kwargs` | `{}` | Method-specific options, as a dict (see below). |
| `use_qasm3` | `False` | Experimental: return OpenQASM 3 instead of OpenQASM 2. |
| `legacy_sparse_transport` | `False` | Send sparse Parquet to preparation adapters without State JSON support. |
| `remove_data` | `True` | Delete the job and its uploaded data once the result is fetched. |
| `job_completion_timeout_sec` | `300` | How long to wait for the job before giving up. |
| `job_submission_retry_timeout_sec` | `1800` | How long to keep retrying a submission the service refuses for a while (HTTP 5xx or 429, a timeout, or a lost connection), e.g. during platform maintenance. Each retry logs a warning. `0` disables retrying; `None` retries without limit. |

If submission still fails, the SDK raises `JobSubmissionError` (a subclass of
pinexq-client's `ApiException`). Its message gives the UTC time of the failure, the
HTTP status and the number of attempts. Submitting again later is safe.

`q_alchemy_as_qasm_parallel(state, option_sets, max_workers=4)` compares option
sets concurrently. Results follow the order of `option_sets`; a failed worker
raises an exception instead of returning an incomplete list. Input serialization
is shared, and `max_workers` bounds concurrent jobs. Already-running jobs finish
their normal cleanup if another worker fails. A supplied HTTP client remains
caller-owned. Processing-step lookups are cached per client for five minutes;
create a new client when changing accounts.

`QAlchemyInitialize` owns a copy of the input amplitudes, so later changes to the
caller's array cannot change the pending initialization. Dense inputs remain
NumPy arrays internally. Upload hashing is controlled by `assign_data_hash`;
the instruction no longer computes the unused `param_hash` attribute.

`InitializationMethods` lives in `q_alchemy.initialize`:

- `AUTO` (default) runs several Tucker candidates (iterative and hierarchical,
  as resources allow) at your fidelity budget and keeps the cheapest realized
  circuit. Trivial inputs such as single-qubit and single-basis states take an
  exact fast path.
- `ITERATIVE_TUCKER` and `HIERARCHICAL_TUCKER` pin one Tucker variant.

#### Method-specific options (`extra_kwargs`)

`extra_kwargs` is passed through to the chosen method. Pass a dict, and the SDK
serializes it for you:

```python
from q_alchemy.initialize import OptParams, InitializationMethods

opt_params = OptParams(
    max_fidelity_loss=0.05,
    initialization_method=InitializationMethods.ITERATIVE_TUCKER,
    extra_kwargs={"max_iterations": 10, "factors_size": 4},
)
```

> ⚠️ **Options are validated per method.** A key that the chosen method does
> not accept fails the job with `Could not build the initialization circuit: ...`
> instead of being silently ignored. In particular, the iterative-Tucker keys
> below are **not** valid under `AUTO`. Pin the method to use them.

| Method | Accepted `extra_kwargs` keys |
|---|---|
| `AUTO` | `cost_function` (`"two_qubit_then_depth"` default, `"cx_then_depth"`, `"depth_then_cx"`, `"cx+depth"`, `"cx"`, `"depth"`), `transpile_optimization_level` (1), `seed_transpiler` (0), `dominant_basis_fast_path` (`True`), `fidelity_tolerance`, `geometric_entanglement`, `check_normalization` (`True`) |
| `ITERATIVE_TUCKER` | `max_iterations` (≤ 0 picks one from the qubit count), `factors_size` (0 = automatic), `max_stepup` (0), `fallback` (`True`), `perturbation` (`None`), `geometric_entanglement` (0.0), `check_normalization` (`True`), `barriers` (`False`; debugging only, hurts transpilation) |
| `HIERARCHICAL_TUCKER` | `geometric_entanglement`, `check_normalization` |

Two interactions worth knowing:

- **Set the fidelity with `max_fidelity_loss` on `OptParams`, not in
  `extra_kwargs`.** The service rejects a conflicting duplicate instead of
  silently replacing the top-level budget. An equivalent duplicate is accepted.
- **Set the gate basis with `OptParams.basis_gates` for all three methods.**
  Under `AUTO`, the hosted QAlchemy initializer also uses it when comparing
  candidates. Do not duplicate `basis_gates` in `extra_kwargs`.

All three initialization methods return logical circuits transpiled to the
supplied gate basis, without physical placement or routing. Under `AUTO`, QTucker
transpiles candidates to that basis before comparison and returns the selected
circuit. For explicit `HIERARCHICAL_TUCKER` and `ITERATIVE_TUCKER` requests, the
ProCon transpiles the synthesized circuit to that basis at optimization level 1.
This applies to single requests and batches; reported circuit costs precede
physical placement and routing.

The SDK accepts gate names through `OptParams.basis_gates`, not Qiskit backend or
Target objects. To use a backend's gate basis, supply its supported unitary gate
names explicitly. Compile the complete application for the actual backend later.
For AUTO's optional `transpile_options`, QTucker ignores physical layout,
coupling-map and scheduling settings and rejects lossy transpilation
(`approximation_degree` must be `1.0`).

Request `return_summary=True` from `q_alchemy_as_qasm` or
`q_alchemy_as_qasm_parallel_states` to inspect the preparation outcome:
`status="OK"` means execution completed; `fidelity_requirement_met=False`
means AUTO returned its best-effort circuit without meeting the requested budget.
The decision is supplied by QTucker. It is `None` for pinned methods and may be
absent in older services. `fidelity_loss` remains an unsimulated estimate;
`fidelity_loss_source` identifies its source and `selection_reason` explains the
AUTO outcome. These fields pass through unchanged. Batch functions always return
lists, including a one-state batch. By default a preparation failure stops a
batch with the original error and the failing state's zero-based index.

Set `OptParams(partial_results=True)` to request recoverable row failures on a
compatible multi-state QASM service. The SDK checks the selected step's schema
before sending the option. If the service reports failed rows, the SDK raises
`BatchPartialFailure`, also from `qiskit_batch_initialize` and
`pennylane_batch_initialize`. Successful circuits remain available on the
exception, and failure summaries preserve the service's error codes and null
metrics. A failed service job (including an all-failed batch), a failed
transport group or a single-state job is not recovered by this option.
To keep the states that were prepared, catch it:

```python
from q_alchemy import BatchPartialFailure
from q_alchemy.initialize import OptParams, q_alchemy_as_qasm_parallel_states

opt_params = OptParams(partial_results=True)
try:
    circuits = q_alchemy_as_qasm_parallel_states(states, opt_params)
except BatchPartialFailure as exc:
    circuits = exc.results  # input order; None where a state failed
    for index, status in exc.failures:
        print(f"state {index} failed: {status}")
    retry = [states[index] for index, _ in exc.failures]
```

### Compressing circuits through PineXQ

`CircuitCompressionService` calls the `compress_circuit` ProcessingStep from
`q-alchemy-circuit-compressor-pinexq`. The SDK accepts a native Qiskit circuit, the
existing SDK `Circuit` type, or a schema-1 `quantum-circuit` envelope (including
`feasibility_report.raw["quantum_circuit"]`). It returns a typed report with the
compressed circuit, exactness semantics, input/baseline/output metrics, accepted
regions, and optional diagnostics. The local SDK does not install or run the
compression engine or a simulator.

```python
from qiskit import QuantumCircuit
from q_alchemy import CircuitCompressionRequest, CircuitCompressionService

circuit = QuantumCircuit(2)
circuit.h(0)
circuit.cx(0, 1)
circuit.cx(0, 1)

with CircuitCompressionService() as service:
    report = service.compress(
        circuit, CircuitCompressionRequest(options={"collect_report": True})
    ).result()

print(report.format_summary())
compressed = report.to_qiskit()
```

The default assumes the complete circuit starts in `|0...0>`
(`equivalence="reachable_subspace"`). For a subroutine with arbitrary input states,
use `CircuitCompressionRequest(options={"equivalence": "operator"})`.
`report.exact` applies to that declared equivalence; it does not imply that a
reachable-subspace result preserves every possible input. Qiskit input conversion
and output transport preserve the top-level global phase, which matters for
subsequent controlled-subroutine use. Bind symbolic global phases before export.

Compression option names and resource limits are validated by the deployed core.
Omitting options sends `{}` and retains its defaults. The SDK adds no duplicate
memory or synthesis ceilings. Transport admission checks are owned by the PineXQ
adapter; region indices in the report refer to its normalized baseline circuit.

`CircuitCompressionParams` follows the other service clients: `api_key` defaults
to `Q_ALCHEMY_API_KEY` (then `PINEXQ_API_KEY`), and `host` defaults to
`Q_ALCHEMY_HOST` or `jobs.api.q-alchemy.com`. Set `step_version="<version>"` to pin a
deployed step, or omit it to discover the visible version. Superseded versions are
retired over time, so a pinned version can stop resolving. Successful result
retrieval removes SDK-created jobs and WorkData by default. Set `remove_data=False`
to retain them. A failure or malformed report preserves the job for diagnosis;
`CircuitCompressionExecutionError` exposes the remote error and its original
exception. Repeating `job.result()` retries retrieval, or returns the cached report
and retries any unfinished cleanup. `job.raw_job` remains available until deletion.

`job_completion_timeout_sec` (default 300) and `job.result(timeout=...)` only limit
the client's wait. They do not cancel the job or set a server computation deadline.
Use the service context manager to close SDK-owned HTTP connections; injected
clients remain owned by the caller.

Install the `qiskit` extra for native circuit conversion. Portable usage needs no
Qiskit: pass `Circuit.qasm3(program)` and consume `report.circuit.payload` or
`report.to_dict()`. See [the runnable example](examples/circuit_compression_service.py).

For the 12-qubit chemistry workload, run:

```bash
python examples/circuit_compression_quantum_chemistry.py
```

[This example](examples/circuit_compression_quantum_chemistry.py) reuses
`build_experiment()` from `feasibility_quantum_chemistry.py`. It builds the full
Hartree--Fock preparation plus correlated evolution circuit (71 one-qubit gates
and 34 CX gates), submits it directly to the compression service, and prints the
input/baseline/compressed metrics and two-qubit gate reduction. The complete
circuit starts in `|0...0>`, so default reachable-subspace compression is used.
It requires the SDK's `qiskit` extra and a Q-Alchemy API key; it does not run the
Feasibility workflow, select a quantum backend, or require IBM credentials.

#### Live circuit-compression tests

`tests/test_circuit_compression.py` uses mocked PineXQ transport. Its optional
ProCon check invokes a locally installed adapter; it does not contact PineXQ.

The separate live suite submits **two real jobs** to the deployed service. With
`Q_ALCHEMY_API_KEY` (or `PINEXQ_API_KEY`) already exported and the SDK's `qiskit`
extra installed, run:

```bash
Q_ALCHEMY_RUN_LIVE_CIRCUIT_COMPRESSION=1 \
  pytest -v -s tests/test_circuit_compression_live_integration.py
```

Optionally set `Q_ALCHEMY_CIRCUIT_COMPRESSION_STEP_VERSION=<version>` to pin the
ProcessingStep, and `Q_ALCHEMY_HOST` to select a different PineXQ host. Both a key
and the explicit live-test flag are required; otherwise these tests skip.

The first test sends a two-qubit circuit with two CX gates, checks that compression
reduces its two-qubit gate count below both the input and the O0 baseline, and
compares the returned statevector with the original. The current compressor
reduces this example from two CX gates to one. The second test checks operator
equivalence and global phase, including reuse as a controlled subroutine. Both
exercise report retrieval, cached results and cleanup of their own jobs/WorkData.
The small local statevector/operator calculations verify the results; compression
itself runs on PineXQ. Successful jobs are removed, while remote execution or
retrieval failures preserve their jobs and data for diagnosis.

### Running experiments with Quantum I/O

For a complete molecular example, run
[the 12-qubit LiH reconstruction notebook](examples/quantum_io_lih_reconstruction.ipynb).
It includes the original sparse CISD target and offers direct ideal simulation,
Aer simulation with an imported IBM device noise model, or an IBM QPU, followed
by reconstruction and sparse-result export in one service request.

For a system initialized in an arbitrary state with a bath starting in its ground
state, see [the system–bath example](examples/quantum_io_system_bath.py). It evolves
both groups and evaluates one observable on the system, without state reconstruction.


State widths, sparse indices, qubit selections and shot counts require integers;
booleans and fractional values are rejected locally. Sparse indices in JSON
remain decimal strings so large basis indices retain their full precision.

Quantum I/O uses typed Python objects throughout the public SDK. Users construct
`State`, `Circuit`, `MeasurementPlan`, `QuantumExperiment`, `Runtime`, and
`ExecutionPlan` objects and receive a typed `ExperimentReport`. The SDK handles the
schema-3 JSON serialization used by PineXQ internally; application code does not need
to assemble contract dictionaries or encode complex amplitudes manually.
`ExperimentReport.format_summary()` uses the same human-readable section layout and
number formatting as the Quantum I/O runtime report, so local/service output remains
consistent at the client boundary.

Quantum I/O removes its SDK-created PineXQ Job and input/output WorkData by default
once `result()` has successfully returned a report. Provider credentials are uploaded
separately as Secret WorkData before they are attached to a Job and never become part of
`QuantumExperiment` or `ExecutionPlan`. Set `QuantumIOParams(remove_data=False)` when
you explicitly want to preserve the complete PineXQ execution lineage.

> **Execution-lineage cleanup happens after successful result retrieval.** If the job
> fails, times out, or returns a report the SDK cannot parse, the Job and its WorkData are
> left in place so the failure can be diagnosed and `result()` retried. If submission
> fails before PineXQ creates a Job, unreferenced WorkData created by that attempt is
> removed when `remove_data=True`. If cleanup itself fails after the report was cached,
> another `result()` call retries the remaining cleanup. After a successful automatic
> cleanup the PineXQ resources are gone: `QuantumIOJob.raw_job` then raises, and
> `QuantumIOJob.removed` is `True`. Use `remove_data=False` if you need to inspect the Job
> afterwards.

#### Structured targets for Quantum I/O and Feasibility

Pass the same target used for initialization to `QuantumExperiment`.
The SDK sends a compact recipe to each service. The worker converts
it once per job and reuses the resulting sparse amplitudes. The two
calls below submit separate jobs and require a configured API key.

```python
from q_alchemy import (
    DeterminantState, FeasibilityRequest, FeasibilityService, QuantumExperiment,
    QuantumIOService, SolutionCriteria,
)

target = DeterminantState(4, [((0, 1), 0.6), ((2, 3), 0.8j)])
experiment = QuantumExperiment(target=target)
request = FeasibilityRequest(
    criteria=SolutionCriteria.common(min_final_state_fidelity=0.999),
)

with QuantumIOService() as service:
    report = service.preflight(experiment).result()
    print(report.preparation.metadata["conversion"])

with FeasibilityService() as service:
    assessment = service.analyze(experiment, request).result()
    print(assessment.recommendation.compute.value)
```

Use Quantum I/O step 0.9.0+ and Feasibility step 0.3.0+ for these inputs.
See the [structured input guide](docs/structured-state-preparation.md)
for projected states, CI, operator actions and conversion limits.
Run `python examples/structured_experiments.py` to preview the request
offline. Add `--submit` to run both jobs.

#### Preflight

Preflight is the simplest Quantum I/O workflow. It prepares the target state and, by
default, independently verifies the preparation with Q-Alchemy's sparse simulator. It
does not run a reference experiment, noisy simulation, or QPU acquisition.

```python
from math import sqrt

from q_alchemy import QuantumExperiment, QuantumIOService, State

a = 1 / sqrt(2)
experiment = QuantumExperiment(
    target=State.dense([a, 0, 0, a]),
)

report = QuantumIOService().preflight(experiment).result()

print(report.mode)  # preflight
print(report.preparation.method)
print(report.preparation.metrics.cx_count)
print(report.preparation_preflight.target_to_prepared_fidelity)
```

See `examples/quantum_io_preflight.py` for the complete preflight example.

#### Ideal simulation

With no explicit execution plan, `run()` uses the deployed Q-Alchemy sparse simulator
as an ideal acquisition source:

```python
from math import sqrt

from q_alchemy import (
    BasisMeasurement,
    MeasurementPlan,
    QuantumExperiment,
    QuantumIOService,
    State,
)

a = 1 / sqrt(2)
experiment = QuantumExperiment(
    target=State.dense([a, 0, 0, a]),
    measurement_plan=MeasurementPlan(
        basis_measurements=(BasisMeasurement("q0-q1", (0, 1)),),
    ),
)

report = QuantumIOService().run(experiment, shots=256).result()
print(report.mode)                       # ideal-simulation
print(report.execution.source_kind)      # ideal-simulator
print(report.execution.basis_distributions[0].probabilities)
```

See `examples/quantum_io_service.py` for a runnable version.

#### Noisy backend simulation

A noisy simulation can use the topology and calibration of a real IBM backend without
submitting a QPU job. The PineXQ runtime constructs `AerSimulator.from_backend(...)`
and reports `source_kind="noisy-simulator"`. An ideal sparse reference can be run in
the same experiment so the report includes observable and distribution error metrics.

```python
import os
from qiskit import QuantumCircuit

from q_alchemy import (
    BasisMeasurement,
    Circuit,
    IBMQuantumCredentials,
    MeasurementPlan,
    PauliObservable,
    QuantumExperiment,
    QuantumIOService,
    State,
    noisy_backend_execution_plan,
)

credentials = IBMQuantumCredentials(token=os.environ["IBM_QUANTUM_TOKEN"])
service = QuantumIOService(ibm_credentials=credentials)
backends = service.backends(provider="ibm", min_num_qubits=2)
backend = min(
    backends,
    key=lambda item: (item.num_qubits, item.pending_jobs or 0, item.name),
)

evolution = QuantumCircuit(2)
evolution.h(0)
evolution.cx(0, 1)

experiment = QuantumExperiment(
    target=State.dense([1, 0, 0, 0]),
    evolution=Circuit.from_qiskit(evolution),
    measurement_plan=MeasurementPlan(
        training=(
            PauliObservable.pauli("ZI", "ZI"),
            PauliObservable.pauli("IZ", "IZ"),
        ),
        validation=(
            PauliObservable.pauli("XX", "XX"),
            PauliObservable.pauli("ZZ", "ZZ"),
        ),
        basis_measurements=(BasisMeasurement("computational", (0, 1)),),
    ),
)

plan = noisy_backend_execution_plan(
    provider="ibm",
    backend=backend.name,
    shots=4096,
    ideal_reference=True,
    estimator=True,
    execution_options={"transpile": True},
)
report = service.run(experiment, execution_plan=plan).result()

print(report.mode)                       # noisy-simulation
print(report.execution.source_kind)      # noisy-simulator
print(report.observable_error)
print(report.distribution_errors)
print(report.held_out_verification_error)
```

No QPU execution occurs in this workflow. IBM credentials are used only to discover the
backend and read the device information needed to construct the calibrated simulator.
The explicit `execution_options={"transpile": True}` compiles the logical preparation,
evolution and measurement circuits to the selected device's native gates and
connectivity. Omit it only when the circuits already satisfy that Target.
`examples/quantum_io_noisy_simulation.py` demonstrates the full typed report, including
preparation diagnostics, complete-circuit metrics, ideal reference, noisy observations,
basis distributions, error metrics, state-estimation output, held-out verification, and
warnings.

#### Quantum hardware

When hardware is needed, backend discovery and execution follow the familiar
service/backend pattern. The experiment object is exactly the same one used for
simulation:

```python
backend = service.backends(provider="ibm", min_num_qubits=2)[0]
report = backend.run(experiment, shots=1024).result()
print(report.mode)                       # qpu
print(report.execution.source_kind)      # qpu
```

For advanced workflows, construct a typed `ExecutionPlan` explicitly. `Runtime.resource`
selects PineXQ runtime resources without exposing credentials in the experiment contract.

#### Compact sparse reconstruction

SDK 0.4.0 can submit preparation, reconstruction-observable generation,
acquisition, fitting, and sparse model export in one Quantum I/O job. Requires
deployed `q-alchemy-quantum-io-pinexq` 0.8.0 or later; the default version discovery
selects the newest deployed step.

```python
from q_alchemy import (
    ExecutionPlan, MeasurementPlan, QuantumExperiment, QuantumIOService,
    Runtime, State,
)

target = State.sparse(num_qubits=2, indices=[0, 3], amplitudes=[2**-.5, 2**-.5])
experiment = QuantumExperiment(
    target,
    measurement_plan=MeasurementPlan.qtucker_reconstruction(block_size=2, rank=1),
)
plan = ExecutionPlan(
    preparation_method="iterative_tucker",
    preparation_options={"basis_gates": ["u", "cx"], "max_fidelity_loss": 1e-3},
    acquisition=Runtime.qalchemy_sparse(),
    estimator=Runtime.qtucker(
        block_size=2, rank=1, n_restarts=4,
        fit_config={"epochs": 600, "learning_rate": .03, "stderr_floor": .01,
                    "seed": 123, "verbose": False},
    ),
    estimation_output={"support": "target", "target_fidelity": True},
)
with QuantumIOService() as service:
    report = service.run(experiment, plan).result()
print(report.format_summary())
report.estimate.sparse_state.save_npz("reconstructed.npz")
```

`preparation_method` accepts `auto` (default), `hierarchical_tucker`, and
`iterative_tucker`. QTucker/core own initialization and logical basis
compilation; the SDK forwards the request. Inspect preparation `found`,
claimed fidelity loss, and preflight diagnostics when using options such as
`fallback=False`.

`qtucker_reconstruction` uses the complete native training family. Defaults
allow training-only fitting; `validation=True` requests an independent disjoint
validation family (optionally `validation_edges` and `validation_paulis`).
No held-out RMSE is claimed when validation is absent.

Direct `Runtime.qalchemy_sparse()` acquisition evaluates expectations without
sampling, uses zero pruning by default, reuses matching preflight/reference
simulation, and reports capping/pruning/exactness. Its configurable
`stderr_floor` (default 1e-12) is a numerical fitting floor, not sampling
uncertainty or a bound on approximation bias. The plan's positive `shots`
value is recorded but unused for sampling.

Sparse export queries the implicit fitted QTucker model without dense
materialization. `estimation_output` also accepts explicit
`support="indices", indices=[...]`, `threshold` (default 0), and
`max_entries` (default None). It does not renormalize the subset:
`sparse_state.norm_squared` and metadata `support_probability` /
`returned_probability` reveal retained mass. Zero survivors are valid.
`target_fidelity` uses the entire original input target support **before**
filtering/capping, so export options cannot inflate it. It compares the input
target with a pure fitted surrogate, rather than certifying a noisy mixed state
or an evolved target. Existing reference-to-estimated surrogate metrics remain
separate. Both wire JSON and NPZ preserve basis indices above 64 bits.
Leave `materialize_statevector_max_qubits` unset to keep fitting output implicit.

Molecule/CISD construction stays local. Supply its sparse amplitudes as the
target; the hosted workflow replaces manual QASM/observable/fit handoffs.
The SDK requires no private Quantum I/O or QTucker package locally.

### Choosing classical or quantum execution with feasibility

Feasibility accepts the same [structured experiment targets](#structured-targets-for-quantum-io-and-feasibility)
as Quantum I/O, including subspace coefficients and projected calculations.

The feasibility API is a separate hosted service. The SDK is only its remote client: it
uploads a `QuantumExperiment` and a portable `FeasibilityRequest`, submits one PineXQ
`assess_feasibility` Job, and returns the final `FeasibilityReport`. The classical-first
decision loop, execution of the configured quantum target (a simulator or a physical
QPU), and evidence collection happen on the service side rather than
in the SDK process.

```python
from q_alchemy import (
    FeasibilityRequest,
    FeasibilityService,
    QuantumExperiment,
    SolutionCriteria,
    State,
)

experiment = QuantumExperiment(target=State.dense([1, 0]))
request = FeasibilityRequest(
    criteria=SolutionCriteria.common(max_observable_rmse=0.01),
)

report = FeasibilityService().analyze(experiment, request).result()
print(report.format_summary())
```

`FeasibilityReport.format_summary()` mirrors the canonical human-readable formatter in
`q-alchemy-feasibility`, including classical and quantum status, resource/quality
criteria, backend/model evidence, recommendation, and next-evidence requests.
Serialized core reports and their canonical summaries are kept
as regression fixtures so later core changes can be checked without installing
the server runtime in the SDK environment.

Classical `Status` describes resource feasibility; `Quality` is a separate assessment.
Quality based on `quantum-io:exact-reference` is explicitly labeled as relative to
the simulated circuit reference, not necessarily the intended target state.
When Quantum I/O reports a contradicted preparation estimate, the summary displays
its warning. The raw evidence and `report.warnings` remain available as well.

The embedded computation's `preparation_preflight.claim_contradicted` is tri-state:
`True` means a certified comparison found more preparation loss than the initializer
estimated; `False` means the comparison passed; `None` (including absent legacy fields)
means no certified comparison is available. `preparation.claimed_fidelity_loss` is
the initializer's estimate, `target_to_prepared_fidelity` is the measured fidelity,
and `preparation_approximation_infidelity` is the measured loss. Quantum I/O owns
the exactness and comparison-tolerance checks. The SDK preserves these fields;
it does not simulate circuits, recompute the verdict, or infer target-relative
energy error from a fidelity discrepancy.

Execution settings use `EvidenceCollectionConfig(execution_options=...)`, separate
from `backend_options`. The default is `{"transpile": True}`. For example:

```python
from q_alchemy import EvidenceCollectionConfig

evidence = EvidenceCollectionConfig(
    provider="aer",
    execution_options={
        "transpile": True,
        "transpile_options": {"optimization_level": 3},
        "estimator_options": {"seed_simulator": 7},
    },
)
```

Use `execution_options={"transpile": False}` only for circuits already compatible
with the selected backend. Legacy execution keys inside `backend_options` are
moved into `execution_options`; conflicting values are rejected locally.
Use `estimator_options` for Pauli-observable execution. `backend_run_options`
(and its legacy alias `run_options`) applies to basis-measurement/count execution.
Retired resource-sweep and attribution controls are no longer constructor
parameters. Their keys in old request JSON are ignored, matching the service.
Feasibility always follows the classical-first workflow; use
`quantum_execution=COMPARE` when both classical and quantum paths are wanted.

To check formatter parity after a core upgrade, run
`tests/generate_feasibility_fixtures.py --check` using a Python environment with
`q-alchemy-feasibility` installed and without the SDK on its import path. If the
core intentionally changes, rerun without `--check`, review the fixture diff,
and run `pytest tests/test_feasibility_contract_alignment.py` in the SDK environment.
The fixture generator only analyzes synthetic evidence; it submits no PineXQ jobs.

Full-circuit compression is enabled by default by the feasibility service. The typed SDK
contract exposes the same control when callers need to disable it or pass compressor
options:

```python
from q_alchemy import CircuitCompressionConfig, EvidenceCollectionConfig

evidence = EvidenceCollectionConfig(
    circuit_compression=CircuitCompressionConfig(
        enabled=True,
        options={"optimization_level": 2},
    )
)
```

When a criterion requires QTucker state-estimation evidence and the experiment does not
supply an explicit estimator training plan, the service can generate the reconstruction
family automatically. `qtucker_config` controls the fitted Tucker model, while
`qtucker_observable_config` controls observable generation and independent validation:

```python
evidence = EvidenceCollectionConfig(
    qtucker_config={
        "blocks": [[0, 1], [2, 3]],
        "ranks": [2, 2],
    },
    qtucker_observable_config={
        "within_block_mode": "all_paulis",
        "cross_block_mode": None,
        "extra_edges": [[0, 2]],
        "validation_edges": [[1, 3]],
        "validation_paulis": "XYZ",
    },
)
```

Every observable returned by QTucker's native reconstruction-observable generator remains
in the training set. Validation is generated separately and is never carved out of that
training family. Direct application diagnostics belong in `MeasurementPlan.observables`;
`training` and `validation` should be used only for an explicit estimator plan.

The default `QuantumExecutionPolicy.WHEN_NEEDED` stops once the classical path is already
sufficient. Estimator-only criteria do not force quantum execution merely so they can be
evaluated. Use `QuantumExecutionPolicy.COMPARE` when the quantum path should run even when
classical execution is feasible. The SDK only serializes this policy; the feasibility
service owns the routing decision.

For an opt-in end-to-end check of the SDK -> PineXQ -> feasibility transport, the
repository includes a live integration test that submits two small Bell-state jobs: one
with compression explicitly disabled and one using the default enabled compression path.
Ordinary test runs skip it. Run it explicitly with:

```bash
Q_ALCHEMY_RUN_LIVE_FEASIBILITY=1 \
Q_ALCHEMY_API_KEY=... \
pytest -v tests/test_feasibility_live_integration.py
```

Set `Q_ALCHEMY_FEASIBILITY_STEP_VERSION` as well when a specific published ProcessingStep
version should be tested; otherwise the SDK selects the latest available version. The live
test does not require IBM credentials because the two-qubit workload is intentionally
classical-first.

The SDK preserves the complete portable report returned by the service.
`report.computation_result` is the feasibility computation-result envelope: it records
which compute path ran, execution mode/source, whether the requested criteria were met,
and whether the result was selected by the recommendation. If feasibility ran a
classical, simulated, or QPU computation, `report.computation_experiment_report`
deserializes the embedded Quantum I/O `ExperimentReport`; the SDK does not rerun that
computation. The nested report uses the same formatter as a directly submitted Quantum
I/O experiment:

```python
computation = report.computation_experiment_report
if computation is not None:
    print(computation.format_summary())
```

For comparison measurements as well as the selected calculation, request all retained
reports explicitly:

```python
from dataclasses import replace
from q_alchemy import ResultScope

request = replace(request, result_scope=ResultScope.ALL)
report = FeasibilityService().analyze(experiment, request).result()
for result in report.require_computation_results():
    computation = result.experiment_report  # existing typed Quantum I/O ExperimentReport
    measurements = computation.execution
    if measurements is None and computation.reference is not None:
        measurements = computation.reference.measurements
    if measurements is not None and measurements.observations is not None:
        for observation in measurements.observations.observations:
            print(result.result_id, result.source_kind, observation.label,
                  observation.value, observation.stderr, observation.shots)
```

`result_scope` accepts `"selected"` (the default) or `"all"` and changes reporting only.
Use the existing `COMPARE` policy to request comparison execution. Under `COMPARE`,
classical may remain the recommendation: its `reference.measurements` and the separate
simulator/QPU report's `execution` are both accessible with `"all"`. The singular
`computation_result` and `computation_experiment_report` keep their existing meanings.

`report.result_scope` acknowledges the applied scope. `report.computation_results`
returns typed `ComputationResult` entries, `()` for an acknowledged empty collection,
or `None` when all results were not provided. Each entry wraps the existing Quantum I/O
report with its `result_id`, evidence request, source, and selection information.
The standard service links extracted evidence through `metadata.result_id`. IDs are
local to the assessment and do not identify backend jobs or imply that a reused
reference was simulated again. `completed` describes reference/execution availability;
inspect the requested measurement labels and quality metrics separately.

If an older service ignores an all-results request, `job.result()` raises
`ResultScopeUnavailableError`. Its `.report` preserves the returned assessment and the
job is retained; a missing collection is never silently treated as empty. Use a worker
containing the updated Feasibility core and PineXQ adapter. Existing selected-result
requests remain compatible with older workers.

The collection preserves available measurement values, uncertainty, and shot metadata
without executing again. Exact reference observations generally have no shot
uncertainty; an ideal simulator acquisition may still use finite shots. Unknown
uncertainty stays unknown. `source_kind` distinguishes ideal/noisy simulators, QPUs,
and replay; Feasibility's `execution_performed` remains QPU-specific.
All-results payloads may be larger, and they cannot recover measurements from a workflow
that failed before returning its report.

Quantum circuits are not returned by default because generated state-preparation circuits can
be large. Request the logical experiment circuit (`P + U`) explicitly on the SDK call:

```python
report = FeasibilityService().analyze(
    experiment,
    request,
    include_quantum_circuits=True,
).result()

circuit = report.quantum_circuit
if circuit is not None:
    print(circuit.draw(output="text"))
```

The service returns the selected logical circuit as portable QASM 3. The SDK reconstructs
the native Qiskit circuit and delegates parsing/rendering to Qiskit; it does not implement a
second circuit parser or drawer. Internal measurement and backend-transpiled circuits
are not returned.

Feasibility core also returns the renderer-neutral experiment graph that describes which
steps ran, were skipped, were unavailable, or were not needed. The SDK never reconstructs
that graph from statuses. With the optional `visualization` extra installed,
`report.experiment_diagram` deserializes the service representation into the shared
`q-alchemy-visualization` `ExperimentDiagram` type:

```python
diagram = report.experiment_diagram
if diagram is not None:
    print(diagram.draw(output="text"))
```

The SDK similarly exposes a requested logical circuit as a native Qiskit
`QuantumCircuit` through `report.quantum_circuit`. Raw diagram and circuit payloads are
transport details retained by `report.to_dict()` rather than separate user-facing APIs.

The visualization package is optional so the public SDK remains installable without the
private Q-Alchemy package feed. Graphical Matplotlib output additionally requires the
`mpl` extra of `q-alchemy-visualization`.

IBM credentials are optional at submission time because the server may prove that the
problem is classically feasible and stop before any quantum-backend evidence is needed.
When credentials are supplied, the SDK transports them as separate Secret WorkData; they
are never serialized into the experiment or feasibility request.

Noisy simulation is not an automatic pre-QPU stage. When simulation is the desired
quantum target, select a simulator explicitly in `EvidenceCollectionConfig`, for example
`provider="aer"`, `backend="aer_simulator"`, optionally with portable `backend_options`.
When IBM is selected, feasibility proceeds from static target checks to physical-QPU
execution when the policy requires quantum evidence.

Use `QuantumIOService` when you explicitly want to execute a particular Quantum I/O plan.
Use `FeasibilityService` when the question is which compute path is sufficient under the
stated solution criteria.

A complete hosted example is available in `examples/feasibility_service.py`. It submits a
small Bell-state workload, prints the canonical feasibility summary and embedded Quantum I/O
report, draws the returned logical experiment circuit with Qiskit when available, and renders
the server-provided experiment diagram when the optional visualization extra is installed.

For a notebook-oriented introduction, see
[`examples/feasibility_h2_dynamics.ipynb`](examples/feasibility_h2_dynamics.ipynb). It uses
the published two-qubit parity-reduced H2 electronic Hamiltonian at 0.735 Angstrom in STO-3G,
starts from the Hartree-Fock molecular reference state, applies one first-order Trotter step,
and runs feasibility in `COMPARE` mode against an Aer target. The final cells display the
canonical `format_summary()`, the server-provided experiment diagram, and the returned logical
`P + U` circuit.

A quantum-chemistry example is available in
[`examples/feasibility_quantum_chemistry.py`](examples/feasibility_quantum_chemistry.py).
It uses an illustrative 12-spin-orbital correlated active-space workload and selects the
quantum target from the environment:

- with `IBM_QUANTUM_TOKEN`, it uses a physical IBM Quantum device;
- with both `IBM_QUANTUM_TOKEN` and `IBM_QUANTUM_BACKEND`, it uses that backend;
- with an IBM token but no backend name, it requests the least-busy suitable backend;
- without an IBM token, it uses `provider="aer"`, `backend="aer_simulator"` with an
  illustrative portable noise model.

`IBM_QUANTUM_INSTANCE` is optional and is forwarded when present. The example uses
`QuantumExecutionPolicy.COMPARE` deliberately so the selected quantum target is actually
executed even if the small classical reference is feasible. Normal feasibility requests can
keep the default `when-needed` policy. Run it with:

```bash
# Required for the hosted Q-Alchemy service.
export Q_ALCHEMY_API_KEY=...

# Optional: physical IBM execution. Omit IBM_QUANTUM_TOKEN for noisy Aer.
export IBM_QUANTUM_TOKEN=...
export IBM_QUANTUM_BACKEND=ibm_example   # optional; otherwise least busy
export IBM_QUANTUM_INSTANCE=...          # optional

 python examples/feasibility_quantum_chemistry.py
 ```

### Verifying preparation circuits with the sparse simulator

Simulator jobs and their WorkData are preserved on execution, timeout or result
download failure for diagnosis. After a successful download, `remove_data=True`
requests cleanup; a cleanup failure logs a warning and still returns the result.

Q-Alchemy also hosts a **sparse state-vector simulator** so you can verify that a
preparation circuit really produces your target state. The typical loop is
**prepare → simulate → verify**:

```python
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, state_fidelity
from q_alchemy import q_alchemy_as_qasm, SparseSimulator

qasm = q_alchemy_as_qasm(target, max_fidelity_loss=0.0)   # prepare
prep = QuantumCircuit.from_qasm_str(qasm)

sim = SparseSimulator()                                    # verify
sv = sim.sparse_statevector(prep)
print("fidelity:", state_fidelity(Statevector(sv.to_dense()), Statevector(target)))
```

`SparseSimulator` also exposes `.counts(...)` and `.tomography(...)`, and it
auto-selects your resource tier from your plan (Standard/Large for everyone,
XLarge for enterprise).

> Preparation's Free allowance is **49,152** for `logical_qubits * canonical_nnz`,
> with batches of up to 100 states per service job. Enterprise allows **20,971,520**.
> The simulator uses Large for Free and XLarge for Enterprise. Technical resource
> limits remain independent; see the limits table in the guide.

📖 **Full guide:** [docs/initialize-and-verify.md](docs/initialize-and-verify.md) ·
🧪 **Runnable notebook:** [examples/simulator_vs_initializer.ipynb](examples/simulator_vs_initializer.ipynb)

### Using the simulator as a Qiskit backend

The hosted simulator is also exposed through Qiskit's standard `BackendV2`
interface — the same way IBM backends are used — so it drops straight into the
Qiskit ecosystem (transpiler, `Sampler`, etc.):

```python
from qiskit import QuantumCircuit, transpile
from q_alchemy import QAlchemyBackend

backend = QAlchemyBackend()                         # reads Q_ALCHEMY_API_KEY from env

qc = QuantumCircuit(2, 2)
qc.h(0); qc.cx(0, 1); qc.measure([0, 1], [0, 1])

job = backend.run(transpile(qc, backend), shots=4096)
print(job.result().get_counts())                    # {'00': ~2048, '11': ~2048}
```

`backend.run(...)` accepts Aer-style options (`shots`, `seed_simulator`,
`save_sparse_statevector`, `save_statevector`, `sparse_index_format`, ...), and
there's an IBM-style `QAlchemyProvider().get_backend()` for discovery. The
resource tier (Large vs the enterprise XLarge) is selected automatically from
your plan — see [the guide](docs/initialize-and-verify.md).

#### `save_statevector` vs `save_sparse_statevector`

Both ask for the state the circuit prepares, and both are served by the same
remote call — the difference is what you get back, and how big it is.

`save_statevector` is the option you already know from Aer. It hands you the
familiar dense `2**n` vector, so `Statevector`, `state_fidelity` and friends all
work unchanged:

```python
qc = QuantumCircuit(2)
qc.h(0); qc.cx(0, 1)                                # no measurement: this is a state export

result = backend.run(qc, save_statevector=True).result()
print(result.data(0)["statevector"])
# [0.70710678+0.j 0.        +0.j 0.        +0.j 0.70710678+0.j]   -> length 2**n
```

Dense exports default to `max_dense_qubits=26` (up to 1 GiB of amplitudes).
Larger requests fail before submission. `SparseStatevectorResult.to_dense()`
enforces the same default; pass a larger `max_dense_qubits` explicitly only when
sufficient memory is available. Backend `run()` options apply only to that job;
use `backend.set_options()` to change defaults for future jobs.

`save_sparse_statevector` is Q-Alchemy's own, and it is the one that scales. It
returns **only the amplitudes the circuit actually populates**, so nothing of
size `2**n` is ever built:

```python
result = backend.run(qc, save_sparse_statevector=True).result()
print(result.data(0)["sparse_statevector"])
# {'format': 'sparse_statevector_v1', 'num_qubits': 2, 'nnz': 2,
#  'index_format': 'hex', 'index_convention': 'little_endian',
#  'indices': ['0x0', '0x3'],
#  'amplitudes': [[0.7071067811865476, 0.0], [0.7071067811865476, 0.0]]}
```

Note the amplitudes are `[real, imag]` pairs: this entry is the simulator's own
JSON payload, passed through untouched. If you would rather have parsed
`complex` values — plus `to_coo()`, `to_arrow()` and `amplitudes_dict()` — go
through the client instead of the backend, which returns a typed
`SparseStatevectorResult`:

```python
from q_alchemy import SparseSimulator

sv = SparseSimulator().sparse_statevector(qc)
print(sv.amplitudes)          # [(0.7071067811865476+0j), (0.7071067811865476+0j)]
print(sv.amplitudes_dict())   # {'0x0': (0.707...+0j), '0x3': (0.707...+0j)}
```

`indices` and `amplitudes` line up element by element, and `nnz` is how many
were stored — two here, not four. That gap is the whole point, and it widens
fast: a 40-qubit state-preparation circuit populating a thousand basis states
returns a thousand amplitudes, while the dense form would need `2**40` complex
numbers, or roughly 17 TB. **A dense export is impossible in that regime; a
sparse one is a few hundred kilobytes.** Standard Qiskit backends offer no
equivalent.

A circuit that populates most of its basis states can still produce a sparse
export large enough to exhaust memory. The default `max_nnz=0` imposes no
amplitude-count cap. Pass a positive `max_nnz` to `backend.run` or
`SparseSimulator.sparse_statevector` to limit the state during simulation.
The compressed runtime introduced in simulator 0.4.0 and used by adapter 0.3.9
applies the cap to each independent state block. The exported state can contain
more than `max_nnz` amplitudes when several blocks are combined. The flat
runtime applies the cap to the whole state. Check `simulation_metadata` in the
sparse result for capping and pruning statistics, including whether
`amplitude_capping_occurred`.

Ask for both together and you pay for one simulation:

```python
result = backend.run(qc, save_statevector=True, save_sparse_statevector=True).result()
dense = result.data(0)["statevector"]               # 2**n numpy array
sparse = result.data(0)["sparse_statevector"]       # nnz entries
```

Use the dense form for small circuits you want to compare against Qiskit
directly; use the sparse form whenever `2**n` would not fit — which is exactly
the regime this simulator exists for. Reach for `sparse_index_format`
(`hex`/`bitstring`) and `sparse_index_convention`
(`little_endian`/`big_endian`) to control how the indices are written, and see
[the guide](docs/initialize-and-verify.md) for feeding a sparse result straight
back into the loader via `to_coo()`.

#### From PennyLane

Follow the [example setup with both integrations](#run-examples-with-both-integrations) for this demo.

Because it's a standard Qiskit backend, you can use it as a PennyLane device via
the [PennyLane–Qiskit plugin](https://github.com/PennyLaneAI/pennylane-qiskit)
(whose original version was written by this SDK's author, Carsten Blank):

```python
import pennylane as qml
from q_alchemy import QAlchemyBackend

dev = qml.device("qiskit.remote", wires=2, backend=QAlchemyBackend(), shots=4096)

@qml.qnode(dev)
def circuit():
    qml.Hadamard(0)
    qml.CNOT([0, 1])
    return qml.counts()
```

## Contributions

We welcome contributions - simply fork the repository of this plugin, and then make a pull request 
containing your contribution. All contributers to this plugin will be listed as authors on the releases.

We also encourage bug reports, suggestions for new features and enhancements!

## Authors

Carsten Blank

## License

The q-alchemy-sdk-py is free and open source, released under the Apache License, Version 2.0.

### Optional Quantum I/O circuit compression

Enable full logical P+U compression through the execution plan. The public SDK transports these settings and requires no
private compressor or Quantum I/O runtime installation:

```python
from dataclasses import replace
from q_alchemy.quantum_io import CircuitCompressionConfig, local_simulator_execution_plan

plan = replace(local_simulator_execution_plan(),
               circuit_compression=CircuitCompressionConfig(enabled=True))
# report = service.run(experiment, plan).result()
# print(report.circuit_compression)
# print(report.format_summary())
```

Quantum I/O compression defaults to disabled; Feasibility keeps its enabled
default. Reports include exactness semantics and input/output metrics, and older
reports remain readable. Preparation claim diagnostics still describe original P.


### Quantum I/O validation and reporting

Execution-plan helpers require positive integer shots; booleans and fractional
values are rejected instead of truncated. The `qiskit-aer` provider alias, like
`aer`, is local simulation and does not require remote-provider credentials.
State serialization rejects zero and nonfinite amplitudes before upload, during
the existing serialization pass. Wire schema versions must be integers, excluding
booleans. Training and held-out Pauli operators must be distinct even when their
labels differ.

Quantum I/O and Feasibility compression summaries use `baseline_metrics` when
available, comparing the compiled baseline with the compressed circuit. Original
logical `input_metrics` remain available; reports from older deployments still use
those metrics when a baseline is absent.

The unused initialization helpers `hash_state_vector` and `encode_statevector`
remain callable for compatibility but emit `DeprecationWarning`. Use the regular
SDK state-upload/initialization API, which manages serialization and identity.

### Feasibility request validation

Feasibility request schema versions must be integer `1`; boolean options and
criterion `required` must be actual booleans, and classical resource counts must be
non-negative integers. Strings such as `"false"` and fractional counts are rejected
instead of silently changing the request. Zero remains a valid explicit memory
budget. These checks are local and require no private Feasibility dependency.
The SDK displays the returned resource and quality conclusions separately.

`FeasibilityRequest` no longer accepts or emits `max_steps`. Remove that argument
from Python construction calls. Legacy schema-v1 request JSON containing the field
remains loadable; its value is ignored. The service attempts each declared evidence
kind at most once per solve, so changing parameters does not trigger another attempt.
Custom retry or parameter-study workflows must run inside a provider or use separate
assessments. No replacement iteration control is required.

`FeasibilityPolicy` now accepts and serializes only `quantum_execution`. Remove
`classical_first` and `dense_memory_utilization_fraction` from Python calls; use
the named `quantum_execution` argument when migrating positional calls. Saved JSON
keys with those names are ignored through the existing unknown-field handling and
are not emitted by new requests. A retired `classical_first=false` key cannot change
the classical-first workflow; automatic dense-statevector fallback remains disabled.

Sparse pruning thresholds in `sparse_config` or nested
`run_options` must be numeric zero. Nonzero, boolean, string, or null values are
rejected locally. Explicit zeros normalize away because Feasibility supplies the
exact-reference settings itself; the default `sparse_config` is `{}`. Other sparse
settings are preserved.

`FeasibilityRequest` rejects `max_nnz` at either config level, including `"auto"`
or null. Use `classical_resources.available_memory_bytes` for the classical quota;
the service derives sparse capacity from the effective worker RAM budget. Remove
explicit caps from saved request JSON and examples. A standalone
`EvidenceCollectionConfig` can still carry `max_nnz` for direct core-provider use
without a RAM limit, but cannot be placed in a portable `FeasibilityRequest`.

### Initialization transport and failure recovery

Initialization inline transport is selected by serialized/base64 payload size (at most 1 MiB), not qubit count; larger payloads use WorkData. Recoverable wait/download/validation failures preserve jobs and data. Exceptions expose initialization_job and, when available, initialization_job_url. With a caller-owned open client, retry run_job on that job; after an SDK-owned client closes, reconstruct Job.from_url using a fresh authenticated client and the saved URL. Supply expected_states for batches. Validated results are cached for cleanup retries; cleanup errors do not discard a successful result. Compression reports validate metrics and accepted-region fields before cleanup. The SDK continues to use public Qiskit.


### Optional logical circuit return

Request the logical experiment circuit with
`QuantumIOService.run(experiment, plan, include_quantum_circuits=True)`.
The default is `False`, with no circuit export cost. The service exports the
existing logical preparation-plus-evolution circuit **after compression**, as
`report.quantum_circuit` in the portable report's inner JSON object. Its envelope
uses `kind="quantum-circuit"`, `schema_version=1`,
`role="logical-experiment-circuit"`, `format="qasm3"`, and a `qasm` program.
It preserves global phase and excludes physical routing and measurement circuits.
No preparation, compression or simulation is repeated to export the circuit.

In the SDK, `report.quantum_circuit` reconstructs a Qiskit `QuantumCircuit` on
access; install the SDK's Qiskit extra. Use
`print(report.quantum_circuit.draw(output="text"))` to print it. The downloaded
payload remains available after job cleanup. Reports without a circuit return
`None`, and ordinary report parsing does not require Qiskit.

PineXQ consumes `service_options.include_quantum_circuits` from the execution-plan
input before parsing the core plan. This is a service option, not an
`ExecutionPlan` field. Direct core callers can use
`run_quantum_experiment(..., include_quantum_circuits=True)` for portable export;
`run_quantum_experiment_report(..., include_quantum_circuits=True)` continues to
retain runtime circuit objects locally without exporting them automatically.

## Worker execution times

`FeasibilityReport.performance` and `ExperimentReport.performance` expose optional
`PerformanceDiagnostics` with typed `PerformanceSpan` entries. Older reports
return `None`. Elapsed values are inclusive wall seconds; nested spans must not
be summed. Use `(trace_id, span_id)` to deduplicate repeated embedded spans and
`parent_span_id` to recover nesting. Evidence collections link to computation
`result_ids`; cache hits link to their original work. These are worker
observations, separate from client polling or round-trip latency.

Preserve the full report before reducing benchmark results to application summaries:

```python
from pathlib import Path
from time import perf_counter

started = perf_counter()
report = service.analyze(experiment, request).result()
client_elapsed_seconds = perf_counter() - started
# Save outside the measured SDK interval; retains preparation/compression and
# simulator resource metadata as well as any worker performance spans.
Path("feasibility-report.json").write_text(report.to_json(indent=2))
if report.performance is not None:
    for span in report.performance.spans:
        print(span.operation, span.elapsed_seconds, span.result_ids)
```

The SDK forwards observed durations without interpreting submit-and-wait time
as pure simulation or queue time. Missing timers are unavailable, not zero.

### Provider execution receipts

New Feasibility workers retain remote execution IDs even when the selected result
is classical. The SDK exposes them without querying a hardware provider:

```python
for attempt in report.execution_attempts or ():
    for submission in attempt["execution_provenance"]["submissions"]:
        print(submission["provider"], submission.get("backend"),
              submission.get("execution_id"), submission["local_outcome"])
```

For `result_scope="all"`, each retained result's
`experiment_report.execution.execution_provenance` contains its full receipts
(when it has an execution). The assessment view keeps IDs, measurement labels and
usage but omits detailed per-circuit metrics/configuration. Older workers may return
`None`; this means unavailable rather than zero jobs. Remote job IDs are separate
from PineXQ job IDs and assessment-local result IDs.

IBM usage collection is optional: pass `collect_job_metrics=True` in the existing
evidence collection `execution_options` to request one best-effort metrics lookup
per completed job. Its timeout/retry policy is the Runtime client's policy; it is
off by default. Provider usage preserves its own units and meaning and must not be
interpreted as SDK elapsed time. Partial receipts survive handled failures in
Feasibility reports; unhandled PineXQ errors still use the existing message-based
error transport. This feature does not provide durable worker-crash recovery.


### Example dependencies

The `examples` extra supports IBM Runtime 0.45.0 or later and Aer 0.17.2 or later.
When you also install the `pennylane` extra, the resolver selects versions that
satisfy the PennyLane–Qiskit bridge. See the [setup command for all examples](#run-examples-with-both-integrations).
