# Copyright 2022-2023 data cybernetics ssc GmbH.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import inspect
import warnings
from typing import Optional, Union

from scipy.sparse import csr_matrix, issparse
import autoray as ar

import pennylane as qml
import numpy as np
from pennylane import math
from pennylane.ops.qubit.state_preparation import StatePrep
from pennylane.operation import Operation, Operator
from pennylane.typing import TensorLike
from pennylane.wires import Wires, WiresLike

from q_alchemy.initialize import (
    BatchPartialFailure,
    OptParams,
    populate_opt_params,
    StructuredState, q_alchemy_as_qasm,
    q_alchemy_as_qasm_parallel_states,
)

# Normalization precision required for compatibility with Qiskit and qclib state preparation.
ATOL = 1e-10
RTOL = 1e-9



def _init_accepts_id(init) -> bool:
    try:
        return "id" in inspect.signature(init).parameters
    except (TypeError, ValueError):
        return False


# PennyLane 0.46 removed the ``id`` argument from ``Operator``/``Operation`` and
# ``StatePrep``. Keep accepting it in our own signatures, and only forward it to
# PennyLane where it is still supported.
_OPERATION_ACCEPTS_ID = _init_accepts_id(Operation.__init__)
_STATEPREP_ACCEPTS_ID = _init_accepts_id(StatePrep.__init__)


def _id_kwargs(id: Optional[str], supported: bool) -> dict:
    if supported:
        return {"id": id}
    if id is not None:
        warnings.warn(
            f"This PennyLane version ({qml.__version__}) no longer supports operator ids; "
            f"ignoring id={id!r}.",
            stacklevel=3,
        )
    return {}


PENNYLANE_SOURCE_TAG = "Source=PennyLane-Integration"


def _pennylane_opt_params(kwargs: dict) -> OptParams:
    """Resolve ``opt_params`` (OptParams, mapping or loose kwargs) to a private copy.

    The caller's object is never modified, and the PennyLane source tag is
    present exactly once however often an operation is built or decomposed.
    """
    if kwargs.get("opt_params") is not None:
        opt_params = populate_opt_params(kwargs["opt_params"])
    else:
        opt_params = OptParams.from_dict(kwargs)
    if PENNYLANE_SOURCE_TAG not in opt_params.job_tags:
        opt_params.job_tags = [*opt_params.job_tags, PENNYLANE_SOURCE_TAG]
    return opt_params


# override qml.math.shape for scipy provider (the default version calls np.toarray())
ar.register_function('scipy', 'shape', lambda x: x.shape)

class AmplitudeEmbedding(StatePrep):
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def __init__(
        self,
        state: Union[TensorLike, csr_matrix],
        wires: WiresLike,
        pad_with=None,
        normalize=False,
        id: Optional[str] = None,
        validate_norm: bool = True,
        **kwargs
    ):
        self.kwargs = kwargs

        super().__init__(
            state,
            wires,
            pad_with=pad_with,
            normalize=normalize,
            validate_norm=validate_norm,
            **_id_kwargs(id, _STATEPREP_ACCEPTS_ID),
        )

        self._hyperparameters['opt_params'] = _pennylane_opt_params(kwargs)

    # pylint: disable=unused-argument
    @staticmethod
    def compute_decomposition(state: TensorLike, wires: WiresLike, **kwargs) -> list[Operator]:
        r"""Representation of the operator as a product of other operators (static method). :

        .. math:: O = O_1 O_2 \dots O_n.


        .. seealso:: :meth:`~.AmplitudeEmbedding.decomposition`.

        Args:
            state (array[complex]): a state vector of size 2**len(wires)
            wires (Iterable, Wires): the wire(s) the operation acts on

        Returns:
            list[Operator]: decomposition into lower level operations

        **Example:**

        >>> qml.AmplitudeEmbedding.compute_decomposition(np.array([1, 0, 0, 0]), wires=range(2))
        [QAlchemyStatePreparation(tensor([1, 0, 0, 0], requires_grad=True), wires=[0, 1])]

        """
        return [QAlchemyStatePreparation(state, wires, id=None, **kwargs)]

    @staticmethod
    def _preprocess(state, wires, pad_with, normalize, validate_norm):
        """Validate and pre-process inputs as follows:

        * If state is batched, the processing that follows is applied to each state set in the batch.
        * Check that the state tensor is one-dimensional.
        * If pad_with is None, check that the last dimension of the state tensor
          has length :math:`2^n` where :math:`n` is the number of qubits. Else check that the
          last dimension of the state tensor is not larger than :math:`2^n` and pad state
          with value if necessary.
        * If normalize is false, check that last dimension of state is normalised to one. Else, normalise the
          state tensor.
        """
        if isinstance(state, (list, tuple)):
            state = math.array(state)

        if "torch" in str(state.dtype):
            state = state.detach().numpy()

        # Promote from `float32` to `float64` to ensure normalization meets the required precision.
        if "float32" in str(state.dtype):
            state = state.astype(np.float64, copy=False)
        if "complex64" in str(state.dtype):
            state = state.astype(np.complex128, copy=False)

        shape = math.shape(state)

        # check shape
        if len(shape) not in (1, 2):
            raise ValueError(
                f"State must be a one-dimensional tensor, or two-dimensional with batching; got shape {shape}."
            )

        n_states = shape[-1]
        dim = 2 ** len(Wires(wires))
        if pad_with is None and n_states != dim:
            raise ValueError(
                f"State must be of length {dim}; got length {n_states}. "
                f"Use the 'pad_with' argument for automated padding."
            )

        if pad_with is not None:
            normalize = True
            if n_states > dim:
                raise ValueError(
                    f"Input state must be of length {dim} or "
                    f"smaller to be padded; got length {n_states}."
                )

            # pad
            if n_states < dim:
                padding = [pad_with] * (dim - n_states)
                if len(shape) > 1:
                    padding = [padding] * shape[0]
                padding = math.convert_like(padding, state)
                state = math.hstack([state, padding])

        if not validate_norm:
            return state

        # normalize
        if "int" in str(state.dtype):
            state = math.cast_like(state, 0.0)

        norm = math.linalg.norm(state, axis=-1)

        if math.is_abstract(norm):
            if normalize:
                state = state / math.reshape(norm, (*shape[:-1], 1))

        elif not math.allclose(norm, 1.0, atol=ATOL, rtol=RTOL):
            if normalize:
                state = state / math.reshape(norm, (*shape[:-1], 1))
            else:
                raise ValueError(
                    f"The state must be a vector of norm 1.0; got norm {norm}. "
                    "Use 'normalize=True' to automatically normalize."
                )

        return state

class QAlchemyStatePreparation(Operation):
    def __init__(self, state_vector, wires, id=None, **kwargs):

        self._hyperparameters = {
            "opt_params": _pennylane_opt_params(kwargs)
        }
        if isinstance(state_vector, StructuredState):
            if state_vector.num_qubits != len(qml.wires.Wires(wires)):
                raise ValueError("Structured state width must match the supplied wires")
            super().__init__(state_vector, wires=wires, **_id_kwargs(id, _OPERATION_ACCEPTS_ID))
            return
        # check if the `state_vector` param is batched
        batched = len(qml.math.shape(state_vector)) > 1

        state_batch = state_vector if batched else [state_vector]

        # apply checks to each state vector in the batch
        for i, state in enumerate(state_batch):
            shape = qml.math.shape(state)

            if issparse(state) and shape[0] == 1:
                # This will happen if we received a sparse matrix; sparse matrices are always 2d.
                # qml convention is to use a (1,2**n) state, so...
                shape = (shape[1],)
            elif len(shape) != 1:
                raise ValueError(
                    f"State vectors must be one-dimensional; vector {i} has shape {shape}."
                )

            n_amplitudes = shape[0]
            if n_amplitudes != 2 ** len(qml.wires.Wires(wires)):
                raise ValueError(
                    f"State vectors must be of length {2 ** len(wires)} or less; vector {i} has length {n_amplitudes}."
                )

            if not qml.math.is_abstract(state):
                norm = qml.math.norm(state) # frobenius, i.e. sqrt(sum(|a|**2)) 
                if not qml.math.allclose(norm, 1.0, atol=ATOL, rtol=RTOL):
                    raise ValueError(
                        f"State vectors have to be of norm 1.0, vector {i} has norm {norm}"
                    )

        super().__init__(state_vector, wires=wires, **_id_kwargs(id, _OPERATION_ACCEPTS_ID))

    @property
    def num_params(self):
        return 1

    # noinspection PyMethodOverriding
    @staticmethod
    def compute_decomposition(state_vector, wires, **hyperparameters):  # pylint: disable=arguments-differ
        opt_params = hyperparameters.get("opt_params", OptParams(basis_gates=["id", "rx", "ry", "rz", "cx"]))
        if not isinstance(state_vector, StructuredState):
            shape = qml.math.shape(state_vector)
            if len(shape) != 1 and not (issparse(state_vector) and shape[0] == 1):
                raise ValueError(
                    "Broadcasting with QAlchemyStatePreparation is not supported. Please use the "
                    "qml.transforms.broadcast_expand transform to use broadcasting with "
                    "QAlchemyStatePreparation."
                )
        if opt_params.use_qasm3:
            warnings.warn("QASM3 not fully supported by pennylane_integration!")
        qasm, summary = q_alchemy_as_qasm(state_vector, opt_params, return_summary=True)
        if opt_params.use_qasm3:
            # remove include
            qasm = "\n".join(
                [line for line in qasm.split("\n") if not line.startswith('include ')]
            ) #... but qubit register are not supported yet?
            loaded_circuit = qml.from_qasm3(qasm, {f"q{i}":wire for i, wire in enumerate(wires[::-1])})
            # Reorder the wires, as the original qasm code assumes qubit 0 is the least significant bit.
            qs = qml.tape.make_qscript(loaded_circuit)() # from_qasm3 does not support 'include'??
            return qs.operations
        else:
            loaded_circuit = qml.from_qasm(qasm)
            # Reorder the wires, as the original qasm code assumes qubit 0 is the least significant bit.
            qs = qml.tape.make_qscript(loaded_circuit)(wires=wires[::-1])
            return [qml.GlobalPhase(-summary["global_phase"])] + qs.operations

def pennylane_batch_initialize(state_vectors, wires, **hyperparameters) -> list:
    """
    Given a list of state vectors (or a single sparse array), 
    submit them as a batch to QAlchemy, and return a list of quantum functions.

    These quantum functions can be integrated into your circuits easily, e.g.:

    ```python
    circ_list = batch_initialization(
            state_vectors=state_vectors,
            wires=range(n_qubits),
            hyperparameters=OptParams(),
    )

    @qml.qnode(dev)
    def circuit_pennylane(circ):
        circ()
        return qml.state()

    states_pennylane = [circuit_pennylane(circ) for circ in circ_list]
    ```

    Args:
        state_vectors ():
        wires ():
        **hyperparameters ():

    Returns:
        list: List of quantum functions preparing requested states.

    Raises:
        BatchPartialFailure: some states could not be prepared. Its ``results``
            holds the quantum functions of the others (``None`` for the failed states).
    """
    opt_params = populate_opt_params(
        hyperparameters.get("opt_params") or OptParams(basis_gates=["id", "rx", "ry", "rz", "cx"])
    )
    if opt_params.use_qasm3:
        warnings.warn("QASM3 not fully supported by pennylane_integration!")
    def convert(qasm, summary):
        if qasm is None:  # a failed state of a BatchPartialFailure
            return None
        if opt_params.use_qasm3: # Currently Pennylane cannot `include`!
            qasm = "\n".join(
                [line for line in qasm.split("\n") if not line.startswith('include ')]
            ) # ... but also does not support qubit registers?
            # Reorder the wires, as the original qasm code assumes qubit 0 is the least significant bit.
            return qml.from_qasm3(qasm, {f"q{i}": wire for i, wire in enumerate(wires[::-1])})
        #unfortunately, we can't do the "wires thing" in the parser. We instead have to make some closures. Ugh.
        loaded_circuit = qml.from_qasm(qasm)
        # Reorder the wires, as the original qasm code assumes qubit 0 is the least significant bit.
        qs = qml.tape.make_qscript(loaded_circuit)(wires=wires[::-1])
        ops = [qml.GlobalPhase(-summary["global_phase"])] + qs.operations
        def circuit_pennylane():
            for op in ops:
                qml.apply(op)
            # no return value??
        return circuit_pennylane # a callable quantum function

    try:
        qasm_list, summary_list = q_alchemy_as_qasm_parallel_states(state_vectors, opt_params, return_summary=True)
    except BatchPartialFailure as exc:
        # Hand back quantum functions, not QASM, for the states that worked.
        raise exc.with_results([convert(q, s) for q, s in zip(exc.results, exc.summaries)]) from None
    return [convert(qasm, summary) for qasm, summary in zip(qasm_list, summary_list)]


