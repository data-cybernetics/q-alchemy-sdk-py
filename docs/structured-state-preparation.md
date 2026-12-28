# Structured state preparation

Use the constructors in `q_alchemy.initialize` to describe a target state for
`q_alchemy_as_qasm`. The SDK validates and serializes the recipe locally.
The preparation service runs the numerical calculation once per input row
and synthesizes the resulting state. No local solver installation is required.
The client sends the supplied coefficients, operators and basis information
to the service. Inspect `state.to_dict()` to see the JSON data before submission.

## Choose the input that matches your data

| Available data | Constructor |
| --- | --- |
| Amplitudes and their computational indices | `SubspaceState(amplitudes, ExplicitSubspace(n, indices))` |
| Solver occupations in coefficient order | `SubspaceState.from_occupations(amplitudes, occupations, num_qubits=n)` |
| Fixed-particle coefficients in increasing basis order | `SubspaceState(amplitudes, ParticleNumberSubspace(n, k))` |
| Determinant expansion | `DeterminantState(n, determinants)` |
| Split alpha and beta masks or CI matrix | `DeterminantState.from_spin_masks` or `.from_ci` |
| Weighted Pauli or ladder products acting once | `OperatorState` or `FermionicState` |
| Lowest eigenstate in a selected basis | `GroundState` |
| One projected unitary action | `EvolvedState` |

If you already have a final vector, a NumPy vector, SciPy sparse vector or
`State.sparse` remains sufficient. If you have only a Hamiltonian, choose a
preparation rule. Applying it once and finding its ground state generally
produce different targets.

## Move coefficients from an external solver

A solver may return amplitudes in an order unrelated to the integer value of
each bit string. Preserve row order. Qubit zero is the least significant bit.
Binary strings place it at the right. In site-first occupation rows it comes first.

```python
from q_alchemy.initialize import SubspaceState

occupations = [(0, 0, 1), (1, 1, 0)]
state = SubspaceState.from_occupations(
    [.6, .8j], occupations, num_qubits=3, invert=True,
)
assert state.to_dict()["recipe"]["space"]["indices"] == ["3", "4"]
```

Use `invert=True` only if a zero in the solver represents computational one.
For a domain exposing `sites`, `dim` and `all_occupations()`, use
`SubspaceState.from_domain(amplitudes, domain, invert=True)`. The SDK enumerates
only those rows. It never allocates a vector of length 2**n to map them.

`SubspaceState.from_sparse(source)` accepts a triplet with `indices`, `values`
and `n_qubits`, a tuple of these fields, or an adapter returning a triplet
from `to_sparse()`. The adapter runs locally. Use unique integer labels or
a two-dimensional uint64 array of words, most significant word first.
For sparse states with existing SDK metadata and dtype, pass `State.sparse`
directly. Structured coefficients use double-precision complex arithmetic.

## Determinants and fermionic products

```python
from scipy.sparse import csr_matrix
from q_alchemy.initialize import DeterminantState, FermionicState

det = DeterminantState(4, [((0, 1), .6), ((2, 3), .8j)])
spin = DeterminantState.from_spin_masks(
    2, [((1, 2), .6), ((2, 1), .8j)], ordering="interleaved",
)
ci = DeterminantState.from_ci(
    2, csr_matrix([[.6, 0], [0, .8j]]), alpha_masks=[1, 2],
    beta_masks=[2, 1], ordering="interleaved",
)
hopped = FermionicState({"+_2 -_0": 1}, "011")
```

A determinant uses a binary mask, integer mask, or strictly increasing occupied
spin-orbital positions. The split constructors take the number of spatial
orbitals and produce twice as many qubits. CI rows are alpha and columns are
beta. Supply the masks in the solver's order. Sparse CI matrices stay sparse.
For split masks the input creation order is all alpha then all beta. In
`blocked` order alpha occupies the low bits. In `interleaved` order alpha
occupies even sites and beta odd sites, including the sign of the permutation.

The service uses Jordan–Wigner occupation encoding. A ladder string acts
right to left. In the example removing orbital 0 and then occupying orbital
2 gives `-|110⟩`. Forbidden products contribute zero. Equal destinations
are summed before final filtering.

## Operator actions and projected calculations

```python
from q_alchemy.initialize import (
    OperatorState, GroundState, EvolvedState, ExcitationSubspace,
)

action = OperatorState({"I": 1, "0Y": .25}, "0000", normalize=True)
space = ExcitationSubspace(4, 1, "00", active_qubits=[0, 1])
hamiltonian = {"0Z": -1, "1Z": -.8, "2Z": -.5, "3Z": -.3, "0X2X": .1}
ground = GroundState(hamiltonian, space, mode="csr")
kicked = EvolvedState({"0Y": .5, "1X": .25}, ground, .05, space, mode="matrix_free")
target = kicked.with_conversion(amplitude_tolerance=1e-14, normalize=True)
```

- A Pauli label can be a full word such as `IIIX` or an indexed product
  such as `0X`. Use a label, numeric mapping, ordered pairs, portable Pauli
  sum, Qiskit Pauli or SparsePauliOp, or a decoded `items` array inside a
  dictionary. Bind symbolic parameters first. Complex JSON coefficients
  use `[real, imaginary]`. A reference can be a basis string, a vector,
  an SDK State or another recipe of the same width.
- `ExcitationSubspace` leaves active bits free. Each other bit may flip
  relative to the bath reference, up to the total Hamming radius. Bath sites
  default to the remaining qubits in ascending order. Reference bit j maps
  to `bath_qubits[j]`. Generated bases are in ascending computational order.
- Projected operators must be Hermitian. `GroundState` computes a lowest
  eigenvector of the projected Hamiltonian. Its phase is arbitrary and a
  degenerate minimum can yield different valid eigenvectors. Optional
  controls are `seed` (124), `tolerance` (1e-11) and `maxiter`.
- `EvolvedState` computes $e^{-itPAP}|\psi\rangle$ for one normalized
  reference supported inside the subspace. The returned circuit initializes
  that target. It does not implement time evolution on arbitrary inputs.
- `csr` stores the projected matrix. `matrix_free` recomputes transitions
  during products to save memory. `native` supports up to 64 qubits.
  Available acceleration is selected automatically. Vectors of subspace
  dimension still consume memory in every mode.

## Submit and interpret a result

```python
from q_alchemy.initialize import q_alchemy_as_qasm, q_alchemy_as_qasm_parallel_states

qasm, summary = q_alchemy_as_qasm(target, return_summary=True, max_fidelity_loss=1e-3)
print(summary["conversion"], summary["fidelity_loss"])
circuits, reports = q_alchemy_as_qasm_parallel_states(
    [action, target], {}, return_summary=True,
)
```

This snippet uses `target` and `action` from the previous section. Set
`Q_ALCHEMY_API_KEY` before submission. Use preparation service 0.5.0 or
later. The SDK selects inline or file transport by serialized byte size.
Legacy sparse Parquet cannot encode recipes. The option
`legacy_sparse_transport=True` raises locally for these inputs.

- All submitted targets must be normalized. Request `normalize=True` when
  the result of an action or a determinant sum needs scaling. A zero state
  fails. Use `with_conversion` once on the final target to remove amplitudes
  of magnitude at or below the tolerance and optionally renormalize.
- `summary["conversion"]` reports final `nnz`. A ground-state calculation
  also reports `energy` and `residual` in the supplied operator's units.
  A final conversion reports `norm_squared_before`, `discarded_weight` and
  `amplitude_loss` (discarded weight divided by the pre-filter squared norm).
  `fidelity_loss` estimates circuit synthesis loss against the retained
  state. It excludes filtering loss and the physical subspace approximation.
- Batch inputs must have equal width. The SDK groups compatible rows and
  restores original order. An invalid recipe or failed solve rejects its
  group before synthesis. Partial results apply to recoverable synthesis
  failures only. Parallel option sets share serialization, with one solve
  per service job.
- Qiskit `QAlchemyInitialize` and `qiskit_batch_initialize` accept these
  targets. For PennyLane use `QAlchemyStatePreparation` or
  `pennylane_batch_initialize`. These are fixed target descriptions.
  Tensor broadcasting and differentiation of recipes are unsupported.

## Resource limits

Subscription complexity is the number of qubits times the final nonzero
amplitude count. A compact request can still expand into a large state.
Conversion has separate worker safeguards. Version 1 accepts up to 4,096
qubits and eight nested state nodes, including the final conversion.
Basis size and generated support are bounded by the smaller of 1,000,000
rows and 64,000,000 divided by the width (rounded down). Each action or
projection allows up to 100 million term–row pairs and up to one million
terms. Projected matrix admission uses a 1 GiB estimate. The service limits
the eigensolver to 10,000 iterations and bounds the absolute evolution time
times the sum of absolute coefficients by 10,000.

Set `max_nnz` on an operator or determinant to limit distinct destinations
during accumulation, including those that later cancel. On `with_conversion`
it limits retained support. These inputs do not override service limits.

## Use a target in Quantum I/O or Feasibility

SDK 0.7.0 exports the same constructors from `q_alchemy` and
`q_alchemy.initialize`. Pass the result directly to `QuantumExperiment`.

```python
from q_alchemy import OperatorState, QuantumExperiment

target = OperatorState({"I": 1, "0X1X": 1j}, "00", normalize=True)
experiment = QuantumExperiment(target=target)
saved = experiment.to_json()
assert QuantumExperiment.from_json(saved).to_dict() == experiment.to_dict()
```

The [two-service example](../examples/structured_experiments.py) shows
preflight and assessment. Each service receives the original recipe,
including any nested ground state. The step version is checked before
upload, including when pinned. Quantum I/O requires 0.9.0+ and Feasibility
requires 0.3.0+. Existing dense and sparse experiments have no new version
check. The recipe has its own version inside the existing experiment envelope.

To use a local solver adapter, call `State.structured(adapter)`. This calls
its `to_sparse()` locally and transfers only its indices, width and values.
Passing a native QTucker object through this path also evaluates it locally.
Choose an SDK constructor to run the calculation on the worker instead.
`State.structured(operator, reference="00", normalize=True)` also supports
a Pauli action with an explicit reference.

Quantum I/O returns `report.preparation.metadata["conversion"]`. The
Feasibility trace includes `assessment.execution_trace["experiment_summary"]["target_conversion"]`.
Check the final `nnz` before interpreting resource costs. Each job has its
own conversion. A projected evolution describes a fixed initial state and
is independent of the experiment’s optional evolution circuit.
