import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from pinexq.client.job_management.hcos import WorkDataLink

import q_alchemy.initialize as api
from q_alchemy.initialize import OptParams, _enable_batch_partial_results, create_processing_input


def selected_step(schema):
    step = Mock()
    step.self_link.return_value.navigate.return_value = SimpleNamespace(parameter_schema=schema)
    return step


def test_batch_partial_results_is_opt_in():
    assert OptParams().partial_results is False
    name, params = create_processing_input(OptParams(), object(), num_states=2)
    assert name == "build_initialization_circuits"
    assert "partial_results" not in params["options"]


def test_supported_step_negotiates_partial_results():
    schema = {"properties": {"options": {"$ref": "#/$defs/InitializeOptions"}},
              "$defs": {"InitializeOptions": {"properties": {"partial_results": {"type": "boolean"}}}}}
    params = {"options": {"opt_params": "{}"}}
    _enable_batch_partial_results(selected_step(json.dumps(schema)), params)
    assert params["options"] == {"opt_params": "{}", "partial_results": True}


@pytest.mark.parametrize("schema", [None, "{}", "not JSON", {"properties": {"options": {}}}])
def test_unsupported_step_fails_before_enabling_option(schema):
    params = {"options": {}}
    with pytest.raises(RuntimeError):
        _enable_batch_partial_results(selected_step(schema), params)
    assert "partial_results" not in params["options"]


def test_single_state_request_does_not_send_batch_option():
    name, params = create_processing_input(OptParams(partial_results=True), object(), num_states=1)
    assert name == "build_initialization_circuit"
    assert "partial_results" not in params["options"]


def test_unrelated_definition_does_not_advertise_batch_option():
    schema = {"properties": {"options": {"properties": {}}},
              "$defs": {"Other": {"properties": {"partial_results": {"type": "boolean"}}}}}
    with pytest.raises(RuntimeError):
        _enable_batch_partial_results(selected_step(schema), {"options": {}})


def test_inline_options_schema():
    schema = {"properties": {"options": {"properties": {"partial_results": {"type": "boolean"}}}}}
    params = {"options": {}}
    _enable_batch_partial_results(selected_step(schema), params)
    assert params["options"]["partial_results"] is True


SUPPORTED = {"properties": {"options": {"properties": {"partial_results": {"type": "boolean"}}}}}


def test_schema_is_fetched_once_per_cached_step():
    step = selected_step(json.dumps(SUPPORTED))
    for _ in range(3):
        _enable_batch_partial_results(step, {"options": {}})
    step.self_link.return_value.navigate.assert_called_once()


def test_unsupported_service_refuses_before_uploading(monkeypatch):
    """A refusal after the upload would leave the states in the account."""
    upload = Mock()
    monkeypatch.setattr(api, "upload_statevector", upload)
    monkeypatch.setattr(api, "find_processing_step", Mock(return_value=selected_step("{}")))
    with pytest.raises(RuntimeError, match="does not advertise partial_results"):
        api.q_alchemy_as_qasm_parallel_states(
            [np.eye(4)[0], np.eye(4)[1]], {"partial_results": True}, client=Mock())
    upload.assert_not_called()


@pytest.mark.parametrize("num_states, sent", [(2, True), (1, False)])
def test_configure_job_sends_the_option_only_to_the_batch_step(monkeypatch, num_states, sent):
    step = selected_step(json.dumps(SUPPORTED))
    step.self_link.return_value.get_url.return_value = "https://example.invalid/steps/1"
    find = Mock(return_value=step)
    create = Mock()
    monkeypatch.setattr(api, "find_processing_step", find)
    monkeypatch.setattr(api, "Job", Mock())
    monkeypatch.setattr(api, "create_job_rapidly", create)
    monkeypatch.setattr(api, "submit_with_retry", lambda submit, timeout_s: submit())
    data = Mock(spec=WorkDataLink)
    data.get_url.return_value = "https://example.invalid/workdata/1"
    api.configure_job(Mock(), OptParams(partial_results=True), data, num_states=num_states)
    assert find.call_args.args[1] == ("build_initialization_circuits" if num_states > 1
                                       else "build_initialization_circuit")
    options = json.loads(create.call_args.kwargs["parameters"])["options"]
    assert ("partial_results" in options) is sent
