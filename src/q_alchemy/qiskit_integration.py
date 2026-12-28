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
from typing import List

import numpy as np
from qiskit import qasm3
from qiskit.circuit import QuantumCircuit, Gate
from qiskit.circuit.instruction import Instruction
from qiskit.quantum_info.states.statevector import Statevector
from scipy.sparse import issparse, sparray

from q_alchemy.initialize import (
    StructuredState, State, BatchPartialFailure, q_alchemy_as_qasm, create_client, OptParams, q_alchemy_as_qasm_parallel_states,
)


class QAlchemyInitialize(Instruction):
    """
    State preparation using Q-Alchemy API

    This class implements a state preparation gate.
    """

    def __init__(self,
                 params: StructuredState | State | Statevector | List[complex] | np.ndarray | sparray,
                 label=None,
                 opt_params: dict | OptParams | None = None):
        """
        Parameters
        ----------
        params: Statevector, list of complex, np.ndarray or sparse array
            A unit vector representing a quantum state.
            Values are amplitudes.

        opt_params: OptParams or dict with the same keys
            The most commonly used fields are:

            max_fidelity_loss: float
                Allowed fidelity loss for approximation (0 <= ``max_fidelity_loss`` <= 1).
                Default ``0.0``, an exact preparation.

            basis_gates: list of str
                Gate names used to transpile the returned circuit for all three
                methods, without physical placement or routing. Under ``AUTO``
                this basis also governs candidate comparison. Explicit Hierarchical
                and Iterative requests receive final ProCon transpilation at
                optimization level 1. Default ``["u", "cx"]``. The SDK accepts
                gate names, not backend or Target objects.

            initialization_method: InitializationMethods
                Which algorithm builds the circuit. Default ``InitializationMethods.AUTO``.

            extra_kwargs: dict
                Method-specific options. They are validated per method: a key the chosen
                method does not accept fails the job. See the README's "Advanced options"
                for the keys each method accepts.

            See ``OptParams`` for the rest.
        """
        if isinstance(params, (State, StructuredState)):
            num_qubits = params.num_qubits
        elif issparse(params):
            params = params.copy()
            num_qubits = int(np.ceil(np.log2(params.shape[0]*params.shape[1])))
        elif isinstance(params, (Statevector, List, np.ndarray)):
            # Own the input without expanding every amplitude into a Python object.
            params = np.array(params, dtype=complex, copy=True)
            num_qubits = int(np.ceil(np.log2(len(params))))
        else:
            raise TypeError("params type not recognized")
        # Qiskit expects params to be a list of params.
        params = [params]
        if opt_params is None:
            self.opt_params = OptParams()
        elif isinstance(opt_params, OptParams):
            self.opt_params = opt_params
        else:
            self.opt_params = OptParams(**opt_params)

        # Built lazily: constructing the instruction (to draw or transpile a
        # circuit) must not require an API key or open a connection pool.
        self._client = None

        if label is None:
            label = "QAl"

        super().__init__("q-alchemy", num_qubits, 0, params=params, label=label)

    @property
    def client(self):
        """HTTP client for this instruction, created on first use."""
        if self._client is None:
            self._client = create_client(self.opt_params)
        return self._client

    def close(self) -> None:
        """Release the HTTP connection pool held by this instruction."""
        if self._client is not None:
            self._client.close()
            self._client = None

    def _define(self):
        # need to unbox params again.
        try:
            qasm, summary = q_alchemy_as_qasm(
                self.params[0], self.opt_params, self.client, return_summary=True
            )
        finally:
            # One definition per instruction; do not hold the pool open for the
            # lifetime of the circuit.
            self.close()
        if self.opt_params.use_qasm3:
            qc = qasm3.loads(qasm)
        else:
            qc = QuantumCircuit.from_qasm_str(qasm)
            qc.global_phase = summary["global_phase"] #n.b. this is zero if use_qasm3
        self.definition = qc

def qiskit_batch_initialize(state_vectors: list[StructuredState | State | Statevector | List[complex] | np.ndarray | sparray] | sparray,
                         labels: list[str] = [],
                         opt_params: dict | OptParams | None = None) -> list[Gate]:
    """
    Submit a batch of state vectors to QAlchemy, and return a list of initialization Gates.

    Args:
        state_vectors (list[StructuredState | State | Statevector | List[complex] | np.ndarray]): A list of states.
        labels (list[str]): A list of gate labels. Defaults to [], in which case gates will be named automatically.
        opt_params (dict | OptParams | None): Optional parameters; see OptParams for details.

    Returns:
        list[Gate]: A list of labeled initialization circuits, one for each state.

    Raises:
        BatchPartialFailure: some states could not be prepared. Its ``results``
            holds the gates of the others (``None`` for the failed states).
    """
    if isinstance(state_vectors, List):
        # avoid expanding sparse matrices!
        params = [(sv if issparse(sv) or isinstance(sv, (State, StructuredState)) else np.asarray(sv, dtype=complex)) for sv in state_vectors]
        num_states = len(params)
    elif issparse(state_vectors):
        params = state_vectors
        num_states = params.shape[0]
    else:
        raise TypeError(f"state_vectors has unexpected type: {type(state_vectors)}")
        
    if opt_params is None:
        opt_params = OptParams()
    elif not isinstance(opt_params, OptParams):
        opt_params = OptParams(**opt_params)

    if labels == []:
        labels = [f"QAl{i}" for i in range(num_states)]
    elif len(labels) == 1:
        labels = [labels[0]] * num_states
    elif len(labels) != num_states:
        raise ValueError(f"Number of labels ({len(labels)}) must be equal to 0, 1, or number of states ({num_states})")

    # if opt_params.assign_data_hash:
    #     param_hash = hashlib.md5(np.asarray(params).tobytes()).hexdigest()
    # else:
    #     param_hash = datetime.datetime.utcnow().timestamp()

    def to_gate(qasm: str | None, summary: dict, label: str) -> Gate | None:
        if qasm is None:  # a failed state of a BatchPartialFailure
            return None
        if opt_params.use_qasm3:
            qc = qasm3.loads(qasm)
        else:
            qc = QuantumCircuit.from_qasm_str(qasm)
            qc.global_phase = summary["global_phase"]
        return qc.to_gate(label=label)

    try:
        qasm_list, summary_list = q_alchemy_as_qasm_parallel_states(
            state_vector=params, opt_params=opt_params, client=None, return_summary=True)
    except BatchPartialFailure as exc:
        # Hand back gates, not QASM, for the states that worked.
        raise exc.with_results(
            [to_gate(qasm, summary, label) for qasm, summary, label in zip(exc.results, exc.summaries, labels)]
        ) from None
    return [to_gate(qasm, summary, label) for qasm, summary, label in zip(qasm_list, summary_list, labels)]
