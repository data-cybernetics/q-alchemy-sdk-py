import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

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
