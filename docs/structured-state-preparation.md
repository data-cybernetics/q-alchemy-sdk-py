# Structured state preparation

Use the constructors in `q_alchemy.initialize` to describe a target state for
`q_alchemy_as_qasm`. The SDK validates and serializes the recipe locally.
The preparation service runs the numerical calculation once per input row
and synthesizes the resulting state. No local solver installation is required.
The client sends the supplied coefficients, operators and basis information
to the service. Inspect `state.to_dict()` to see the JSON data before submission.

## Choose the input that matches your data

Follow a link in the first column. Each example defines `state` independently
and runs offline. To inspect the request, run `print(state.to_dict())`.
To build a circuit, use the [submission example](#submit-and-interpret-a-result)
with any of these states.

| Available data | Constructor |
| --- | --- |
| [1. Amplitudes and their computational indices](#1-explicit-indices) | `SubspaceState` with `ExplicitSubspace` |
| [2. Solver occupations in coefficient order](#2-solver-occupations) | `SubspaceState.from_occupations` |
| [3. Fixed-particle coefficients in increasing basis order](#3-fixed-particle-number) | `SubspaceState` with `ParticleNumberSubspace` |
| [4. Determinant expansion](#4-determinant-expansion) | `DeterminantState` |
| [5. Split alpha and beta masks or CI matrix](#5-spin-masks-or-a-ci-matrix) | `DeterminantState.from_spin_masks` or `.from_ci` |
| [6. Weighted Pauli or ladder products acting once](#6-pauli-or-fermionic-actions) | `OperatorState` or `FermionicState` |
| [7. Lowest eigenstate in a selected basis](#7-projected-ground-state) | `GroundState` |
| [8. One projected unitary action](#8-projected-evolution) | `EvolvedState` |

If you already have a final vector, you can still pass a NumPy vector,
SciPy sparse vector or `State.sparse`. If you have a Hamiltonian, choose
whether to apply it once (6), find a ground state (7) or evolve a reference (8).

In a basis string, qubit 0 is the rightmost bit. The expected states below
describe the normalized targets before circuit synthesis, up to global phase.

### 1. Explicit indices

Use this when you know the integer label of each nonzero amplitude.
Keep the coefficients paired with their labels, even when the labels are unsorted.

```python
from q_alchemy.initialize import ExplicitSubspace, SubspaceState

indices = [5, 2]
amplitudes = [0.6, 0.8j]
state = SubspaceState(amplitudes, ExplicitSubspace(3, indices))
```

**Expected state** — `0.6 |101⟩ + 0.8i |010⟩`. Index 5 takes the first
coefficient and index 2 takes the second.

### 2. Solver occupations

Use this when the solver returns one occupation row per coefficient.
Each row below lists qubits in the order `(q0, q1, q2)`.

```python
from q_alchemy.initialize import SubspaceState

occupations = [(1, 0, 0), (0, 1, 1)]
state = SubspaceState.from_occupations(
    [0.6, 0.8j], occupations, num_qubits=3,
)
assert state.to_dict()["recipe"]["space"]["indices"] == ["1", "6"]
```

**Expected state** — `0.6 |001⟩ + 0.8i |110⟩`. The first entry of each
occupation row becomes the rightmost bit of the basis string.

Use `invert=True` only if the solver uses zero for computational one.
A solver domain exposing `sites`, `dim` and `all_occupations()` can be passed
to `SubspaceState.from_domain(amplitudes, domain, invert=True)` for that
convention. The SDK enumerates only the supplied rows.

### 3. Fixed particle number

Use this when the coefficients cover **every** configuration with a fixed
particle count in increasing integer order. For three qubits and one particle,
the labels are 1, 2 and 4, corresponding to `001`, `010` and `100`.

```python
from q_alchemy.initialize import ParticleNumberSubspace, SubspaceState

space = ParticleNumberSubspace(3, 1)
state = SubspaceState([0.6, 0.0, 0.8], space)
```

**Expected state** — `0.6 |001⟩ + 0.8 |100⟩`. The zero reserves the slot
for `010`. If your solver omits that slot, use [explicit indices](#1-explicit-indices).

### 4. Determinant expansion

Use this when each term lists occupied spin orbitals. Orbitals are numbered
from zero, and the tuple for each determinant must be strictly increasing.

```python
from q_alchemy.initialize import DeterminantState

determinants = [
    ((0, 1), 0.6),
    ((2, 3), 0.8j),
]
state = DeterminantState(4, determinants)
```

**Expected state** — `0.6 |0011⟩ + 0.8i |1100⟩`. The first argument counts
spin orbitals. Each tuple can also be supplied as an integer or binary mask.

### 5. Spin masks or a CI matrix

These two inputs describe the same state. Both constructors take the
number of **spatial** orbitals. Two spatial orbitals give four qubits.
Each mask selects spatial orbitals for one spin species.

**Separate alpha and beta masks.** In each pair, the alpha mask comes first.

```python
from q_alchemy.initialize import DeterminantState

terms = [((1, 2), 0.6), ((2, 1), 0.8j)]
state = DeterminantState.from_spin_masks(2, terms, ordering="interleaved")
```

**Configuration interaction (CI) matrix.** Supply the row and column masks
in the order used by the solver. The two diagonal entries below correspond
to the same mask pairs as above. Sparse CI matrices stay sparse.

```python
from scipy.sparse import csr_matrix
from q_alchemy.initialize import DeterminantState

coefficients = csr_matrix([[0.6, 0.0], [0.0, 0.8j]])
state = DeterminantState.from_ci(
    2, coefficients, alpha_masks=[1, 2], beta_masks=[2, 1],
    ordering="interleaved",
)
```

**Expected state for both** — `0.6 |1001⟩ − 0.8i |0110⟩`. The input assumes
all alpha creation operators precede all beta operators. Interleaving assigns
alpha to even sites and beta to odd sites. For the second term, putting
alpha site 2 and beta site 1 into ascending order requires one swap, giving
the minus sign. With `ordering="blocked"`, alpha occupies the low bits.
If the solver already applied this sign, use its final computational labels
with [explicit indices](#1-explicit-indices).

### 6. Pauli or fermionic actions

Use an explicit reference when applying an operator once. The result of
the action determines the target amplitudes.

**Pauli sum.** Apply the identity and a two-qubit flip to `|000⟩`, then
normalize the sum.

```python
from q_alchemy.initialize import OperatorState

state = OperatorState({"I": 1, "0X1X": 1j}, reference="000", normalize=True)
```

**Expected state** — `(|000⟩ + i |011⟩) / √2`. The indexed product
`0X1X` flips qubits 0 and 1.

**Fermionic ladder products.** Keep part of the reference and move a
particle from orbital 0 to orbital 2 in the other term.

```python
from q_alchemy.initialize import FermionicState

terms = {"+_0 -_0": 0.6, "+_2 -_0": 0.8}
state = FermionicState(terms, reference="011")
```

**Expected state** — `0.6 |011⟩ − 0.8 |110⟩`. Operators act right to left.
The first term counts occupation of orbital 0. In the second term, orbital
1 remains occupied, giving a negative Jordan–Wigner sign. Forbidden products
contribute zero. Contributions to the same destination are summed before filtering.

### 7. Projected ground state

Use this when you have a Hamiltonian and a basis in which to find its
lowest-energy state. In the one-particle basis `|01⟩, |10⟩`, the product
`XX` exchanges the two configurations.

```python
from q_alchemy.initialize import GroundState, ParticleNumberSubspace

space = ParticleNumberSubspace(2, 1)
hamiltonian = {"XX": -1.0}
state = GroundState(hamiltonian, space, mode="csr")
```

**Expected state** — `(|01⟩ + |10⟩) / √2`, with energy `-1`. The symmetric
combination is the lower-energy eigenvector of `-XX` in this basis.

### 8. Projected evolution

Use this when you know the initial state, generator, evolution time and
allowed subspace. Start in `|01⟩` and evolve under `XX` for a time of π/4.

```python
from math import pi
from q_alchemy.initialize import EvolvedState, ParticleNumberSubspace

space = ParticleNumberSubspace(2, 1)
state = EvolvedState({"XX": 1.0}, "01", pi / 4, space, mode="matrix_free")
```

**Expected state** — `(|01⟩ − i |10⟩) / √2`. The exponential gives
`cos(t) |01⟩ − i sin(t) |10⟩`. The circuit initializes this particular
output state. It does not implement the unitary on arbitrary inputs.

## Submit and interpret a result

After running any one of the eight examples, use its `state` in this call.
Set `Q_ALCHEMY_API_KEY` first. This step submits a job to the preparation
service (version 0.5.0 or later).

```python
from q_alchemy.initialize import q_alchemy_as_qasm

qasm, summary = q_alchemy_as_qasm(state, return_summary=True, max_fidelity_loss=1e-3)
print(qasm)
print(summary["conversion"], summary["fidelity_loss"])
```

The SDK selects inline or file transport by serialized byte size.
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

## Combine a ground state and an evolution

Here the reference is itself a projected ground state. The final filter
applies after evolution. Both targets have four qubits, so they can share
a batch. The last code block in this section submits a hosted job.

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

```python
from q_alchemy.initialize import q_alchemy_as_qasm_parallel_states

circuits, reports = q_alchemy_as_qasm_parallel_states(
    [action, target], {}, return_summary=True,
)
```

## Import an existing sparse state

`SubspaceState.from_sparse(source)` accepts a triplet with `indices`, `values`
and `n_qubits`, a tuple of these fields, or an adapter returning a triplet
from `to_sparse()`. The adapter runs locally. Use unique integer labels or
a two-dimensional uint64 array of words, most significant word first.
For sparse states with existing SDK metadata and dtype, pass `State.sparse`
directly. Structured coefficients use double-precision complex arithmetic.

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

The SDK exports the same constructors from `q_alchemy` and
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
