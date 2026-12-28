import base64
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from q_alchemy import initialize as init
from q_alchemy.quantum_io_contract import State, PortablePauliSum
from q_alchemy.initialize import (
    DeterminantState, OperatorState, FermionicState, ExplicitSubspace, SubspaceState,
    ExcitationSubspace, ParticleNumberSubspace, GroundState, EvolvedState, _prepare_statevector,
)
s = ExcitationSubspace(3, 1, "00", active_qubits=[0])
ground = GroundState({"0Z": -1, "1Z": -1, "2Z": -1}, s, mode="matrix_free")
items = dict(
    ordered=SubspaceState([0.6, 0.8j], ExplicitSubspace(3, [5, 2])),
    fixed=SubspaceState([0., 1., 0.], ParticleNumberSubspace(3,1)),
    pauli=OperatorState({"I": .6, "0Y": .8}, "000"),
    ladder=FermionicState({"+_2 -_0": 1}, "011"),
    determinant=DeterminantState(3, [((1,),1), ((0,),1), ((0,),-1)]),
    ci=DeterminantState.from_spin_masks(2, [((2,1),1)], ordering="interleaved"),
    ground=ground,
    evolved=EvolvedState({"1Y": 1}, ground, 0.25, s).with_conversion(normalize=True, amplitude_tolerance=1e-14),
    wide=OperatorState({"71X":1},"0"*72),
    cutoff=SubspaceState([.6,.8j],ExplicitSubspace(3,[0,1])).with_conversion(normalize=True,amplitude_tolerance=.61),
)

def test_contract_fixture():
    expected = json.loads(Path(__file__).with_name("structured_v1.json").read_text())
    assert {k: json.loads(_prepare_statevector(v)[0]) for k, v in items.items()} == expected


def test_domain_preserves_order_and_bit_mapping():
    domain = SimpleNamespace(dim=2, sites=3, all_occupations=lambda: iter([(0,1,0), (1,0,1)]))
    state = SubspaceState.from_domain([.6, .8j], domain, invert=True)
    assert state.to_dict() == items["ordered"].to_dict()
    domain.dim = 3
    with pytest.raises(ValueError, match="dimension"):
        SubspaceState.from_domain([.6, .8j], domain)


def test_sparse_ci_and_wide_indices_without_densification(monkeypatch):
    matrix = sparse.csr_matrix([[0, 1], [0, 0]])
    monkeypatch.setattr(type(matrix), "toarray", lambda *a: pytest.fail("densified"))
    state = DeterminantState.from_ci(2, matrix, [2,1], [2,1], ordering="interleaved")
    assert state == items["ci"]
    ref = State.sparse(num_qubits=129, indices=[1 << 128], amplitudes=[1])
    encoded, width = _prepare_statevector(OperatorState("128X", ref))
    assert width == 129 and str(1 << 128).encode() in encoded
    assert len(encoded) < 400
    assert len(_prepare_statevector(GroundState({"0Z":1}, ParticleNumberSubspace(80,40)))[0]) < 500


def test_external_labels_and_reference_types():
    class Terms:
        def to_json(self):
            return '{"items":[["I",0.6],["0Y",[0.8,0]]]}'

        def __array__(self, *args, **kwargs):
            pytest.fail("coerced operator into a matrix")

    assert OperatorState(Terms(), "000") == items["pauli"]
    assert OperatorState(PortablePauliSum([("I",.6), ("0Y",.8)]), "000") == items["pauli"]
    for ref in ([1,0,0,0], np.array([1,0,0,0]), sparse.csr_matrix([[1,0,0,0]])):
        assert OperatorState("0X", ref).num_qubits == 2


def test_qiskit_operator_and_gate():
    pytest.importorskip("qiskit")
    from qiskit.quantum_info import SparsePauliOp, Pauli
    from q_alchemy.qiskit_integration import QAlchemyInitialize
    op = SparsePauliOp.from_list([("XY", 1j)])
    assert OperatorState(op, "00").to_dict()["recipe"]["terms"] == [["XY", [0,1]]]
    with pytest.raises(TypeError, match="reference"):
        _prepare_statevector(op)
    assert OperatorState(Pauli("XY"), "00") == OperatorState("XY", "00")
    gate = QAlchemyInitialize(items["wide"])
    assert gate.num_qubits == 72 and gate.params[0] == items["wide"]


def test_pennylane_structured_width():
    pytest.importorskip("pennylane")
    from q_alchemy.pennylane_integration import QAlchemyStatePreparation
    assert QAlchemyStatePreparation(items["pauli"], wires=range(3)).num_params == 1
    with pytest.raises(ValueError, match="width"):
        QAlchemyStatePreparation(items["pauli"], wires=range(2))


@pytest.mark.parametrize("bad", [
    lambda: ExplicitSubspace(3, [1,1]),
    lambda: ExcitationSubspace(10**9, 1, 0),
    lambda: GroundState({"0Z":1}, s, maxiter=10001),
    lambda: ExplicitSubspace(3, [8]),
    lambda: ParticleNumberSubspace(3, True),
    lambda: ExcitationSubspace(3, 1, 0, active_qubits=[0], bath_qubits=[0,1]),
    lambda: OperatorState("XYZ", "00"),
    lambda: OperatorState("0X0Y", "00"),
    lambda: OperatorState({"0X": np.inf}, "00"),
    lambda: OperatorState("0X", "00", normalize=1),
    lambda: FermionicState({"+_9":1}, "00"),
    lambda: DeterminantState(3, [((1,0),1)]),
    lambda: SubspaceState([1], ParticleNumberSubspace(3, 1)),
    lambda: GroundState({"0Z":1}, ExplicitSubspace(72,[1]), mode="native"),
    lambda: EvolvedState("0X", "00", .2, s),
    lambda: items["pauli"].with_conversion(amplitude_tolerance=-1),
])
def test_reject_before_submission(bad):
    with pytest.raises(ValueError):
        bad()


@pytest.fixture
def supported(monkeypatch):
    step = SimpleNamespace(processing_step_hco=SimpleNamespace(version="0.5.0"))
    monkeypatch.setattr(init, "find_processing_step", lambda *args: step)
    return step


def test_reject_old_adapter_before_upload(supported, monkeypatch):
    supported.processing_step_hco.version = "0.4.23"
    monkeypatch.setattr(init, "_run_state_batch", lambda *a, **kw: pytest.fail("uploaded"))
    with pytest.raises(RuntimeError, match="0.5.0"):
        init.q_alchemy_as_qasm_parallel_states([np.ones(8), items["pauli"]], {}, client=object())
    with pytest.raises(RuntimeError, match="0.5.0"):
        init.q_alchemy_as_qasm(items["pauli"], client=object())


def test_parallel_legacy_and_batch_order(monkeypatch, supported):
    state = items["pauli"]
    with pytest.raises(ValueError, match="legacy_sparse_transport"):
        _prepare_statevector(state, legacy_sparse_transport=True)
    with pytest.raises(ValueError, match="width"):
        init._batch_state_groups([state, items["wide"]])
    seen = []

    def run(data, opt, client, *, num_states):
        seen.append(data)
        if isinstance(data, list) and data[0]["representation"] == "structured":
            return [v["recipe"]["kind"] for v in data], [{"status": "OK"}] * num_states
        return ["legacy"] * num_states, [{"status": "OK"}] * num_states

    monkeypatch.setattr(init, "_run_state_batch", run)
    result = init.q_alchemy_as_qasm_parallel_states(
        [state, np.ones(8)/np.sqrt(8), items["ground"], sparse.csr_matrix([[1]+[0]*7])],
        {}, client=object())
    assert result == ["pauli","legacy","ground","legacy"]
    assert len(seen) == 3
    monkeypatch.setattr(init, "_run_prepared_statevector", lambda payload, *args: payload)
    assert init.q_alchemy_as_qasm_parallel(state, [{}, {}], client=object()) == [
        _prepare_statevector(state)[0]] * 2


@pytest.mark.parametrize("inline", [True, False])
def test_public_submission(monkeypatch, inline, supported):
    row = items["evolved"]
    payload, _ = _prepare_statevector(row)
    monkeypatch.setattr(init, "MAX_INLINE_STATE_BYTES", len(payload)*2 if inline else 0)
    upload = object()
    def put(client, data, opt):
        assert not inline and data == payload
        return upload

    def configure(**kw):
        value = kw["statevector_data"]
        assert kw["statevector_type"] == "json"
        if inline:
            assert base64.b64decode(value) == payload
        else:
            assert value is upload

    monkeypatch.setattr(init, "_upload_statevector_payload", put)
    monkeypatch.setattr(init, "configure_job", configure)
    report = {"conversion": {"energy": -3.}}
    monkeypatch.setattr(init, "run_job", lambda *args: (report, "circuit"))
    assert init.q_alchemy_as_qasm(row, client=object(), return_summary=True) == ("circuit", report)



def test_packed_coordinates_and_custom_source():
    source = SimpleNamespace(to_sparse=lambda: (np.array([[1, 0, 3]], dtype=np.uint64), [1], 129))
    state = SubspaceState.from_sparse(source)
    assert state.to_dict()["recipe"]["space"]["indices"] == [str((1 << 128) + 3)]
    with pytest.raises(ValueError, match="uint64"):
        SubspaceState.from_sparse((np.array([[1, 2]]), [1], 129))
    with pytest.raises(ValueError, match="final"):
        OperatorState("0X", items["cutoff"])


def test_documented_offline_example(monkeypatch):
    import runpy
    path = Path(__file__).parents[1] / "examples" / "structured_state_preparation.py"
    monkeypatch.setattr("sys.argv", [str(path)])
    sample = runpy.run_path(str(path), run_name="__main__")
    for state in sample["examples"]().values():
        payload, width = _prepare_statevector(state)
        assert json.loads(payload)["num_qubits"] == width


def test_qiskit_batch_keeps_recipe(monkeypatch):
    pytest.importorskip("qiskit")
    from q_alchemy import qiskit_integration as adapter

    def submit(**kw):
        assert kw["state_vector"] == [items["pauli"]]
        return ['OPENQASM 2.0; include "qelib1.inc"; qreg q[3]; x q[0];'], [{"global_phase":0.}]

    monkeypatch.setattr(adapter, "q_alchemy_as_qasm_parallel_states", submit)
    gate, = adapter.qiskit_batch_initialize([items["pauli"]])
    assert gate.num_qubits == 3


def test_pennylane_decomposition(monkeypatch):
    pytest.importorskip("pennylane_qiskit")
    pytest.importorskip("pennylane")
    from q_alchemy import pennylane_integration as adapter
    monkeypatch.setattr(adapter, "q_alchemy_as_qasm", lambda *a, **kw: (
        'OPENQASM 2.0; include "qelib1.inc"; qreg q[3]; x q[0];', {"global_phase": 0.}))
    op = adapter.QAlchemyStatePreparation(items["pauli"], wires=range(3))
    assert op.decomposition()[-1].name == "PauliX"
