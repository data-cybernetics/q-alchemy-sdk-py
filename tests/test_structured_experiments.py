"""Test contract round trips and both hosted upload paths without a service."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from q_alchemy import (
    FeasibilityRequest, FeasibilityService, OperatorState, QuantumExperiment,
    QuantumIOService, SolutionCriteria, State, StructuredState,
)
from q_alchemy import feasibility, quantum_io

FIXTURES = json.loads(Path(__file__).with_name("structured_v1.json").read_text())


@pytest.mark.parametrize("key", FIXTURES)
def test_v1_round_trip(key):
    recipe = FIXTURES[key]
    experiment = QuantumExperiment(State.from_dict(recipe))
    encoded = experiment.to_json()
    assert json.loads(encoded)["target"] == recipe
    restored = QuantumExperiment.from_json(encoded)
    assert restored == experiment
    assert restored.to_dict() == experiment.to_dict()
    assert isinstance(restored.target, StructuredState)
    assert restored.target.representation == "structured"


def test_sparse_adapter_evaluated_once():
    class Source:
        calls = 0

        def to_sparse(self):
            self.calls += 1
            return [1 << 128], [1j], 129

    source = Source()
    experiment = QuantumExperiment(source)
    target = experiment.to_dict()["target"]
    assert target["recipe"]["space"]["indices"] == [str(1 << 128)]
    assert QuantumExperiment.from_json(experiment.to_json()).to_dict()["target"] == target
    assert source.calls == 1


@pytest.mark.parametrize("bad", [
    {"version": False}, {"version": 2}, {"num_qubits": -1}, {"dtype": "float32"},
    {"recipe": {"kind": "invalid"}}, {"recipe": {"kind": "pauli"}},
    {"recipe": {"kind": "basis", "api_key": "private"}},
    {"recipe": {"kind": "basis", "index": "8"}},
    {"recipe": dict(FIXTURES["pauli"]["recipe"], terms=[["8Z", [1, 0]]])},
    {"recipe": dict(FIXTURES["ordered"]["recipe"], amplitudes=[])},
])
def test_bad_envelope(bad):
    with pytest.raises(ValueError):
        State.from_dict({**FIXTURES["pauli"], **bad})


@pytest.mark.parametrize("module,service_type,version", [
    (quantum_io, QuantumIOService, "0.9.0"),
    (feasibility, FeasibilityService, "0.3.0"),
])
def test_step_version_and_compact_upload(monkeypatch, module, service_type, version):
    step = Mock()
    service = service_type(client=object())
    monkeypatch.setattr(service, "_step", lambda name: step)
    monkeypatch.setattr(module, "Job", Mock())
    monkeypatch.setattr(module, "create_job_rapidly", Mock())
    upload = Mock(return_value=SimpleNamespace(get_url=lambda: "https://work/data"))
    monkeypatch.setattr(service, "_upload_json", upload)
    target = OperatorState("71X", "0" * 72)
    experiment = QuantumExperiment(target)
    request = FeasibilityRequest(criteria=SolutionCriteria.common(min_final_state_fidelity=.99))

    def submit():
        if module is quantum_io:
            return service.preflight(experiment)
        return service.analyze(experiment, request)

    for unsupported in ("0.0.1", version + "rc1", None):
        step.processing_step_hco.version = unsupported
        with pytest.raises(RuntimeError, match=version):
            submit()
        upload.assert_not_called()
    step.processing_step_hco.version = version
    submit()
    first, second = upload.call_args_list
    assert first.args[0] == "quantum_experiment.json"
    assert first.args[1]["target"] == FIXTURES["wide"]
    assert second.args[0] in ("execution_plan.json", "feasibility_request.json")
    assert len(experiment.to_json()) < 1024



def test_shared_operator_shortcut_and_final_conversion():
    recipe = State.structured({"I": 1, "XX": 1}, reference="00", normalize=True)
    assert recipe.to_dict() == OperatorState({"I": 1, "XX": 1}, "00").with_conversion(
        normalize=True).to_dict()
    assert State.structured(recipe) is recipe


def test_example_is_offline_by_default(monkeypatch, capsys):
    import runpy
    path = Path(__file__).parents[1] / "examples" / "structured_experiments.py"
    monkeypatch.setattr("sys.argv", [str(path)])
    runpy.run_path(str(path), run_name="__main__")
    target = json.loads(capsys.readouterr().out)["target"]
    assert target["recipe"]["kind"] == "determinants"
