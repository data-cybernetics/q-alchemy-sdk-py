"""A batch in which some states fail raises BatchPartialFailure carrying the rest.

The server's batch output is faked, so these run in the keyless PR check.
"""
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.sparse import coo_array, coo_matrix

import q_alchemy
import q_alchemy.initialize as api
from q_alchemy.initialize import BatchPartialFailure

QASM = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nx q[0];\n'
OK = {"status": "OK", "global_phase": 0.0}


def failed(reason="ERROR: synthesis did not converge"):
    return {"status": reason}


def dense_states(n):
    rng = np.random.default_rng(7)
    states = rng.normal(size=(n, 8)) + 1j * rng.normal(size=(n, 8))
    return list(states / np.linalg.norm(states, axis=1, keepdims=True))


@pytest.fixture
def fake_batch(monkeypatch):
    """Run the real batch path against a faked service result."""
    monkeypatch.setattr(api, "upload_statevector", Mock(return_value=object()))
    monkeypatch.setattr(api, "configure_job", Mock(return_value=Mock()))
    cleanup = Mock()
    monkeypatch.setattr(api, "clean_up_job", cleanup)

    def serve(summaries, circuits):
        monkeypatch.setattr(api, "extract_result", Mock(return_value=(summaries, circuits)))
        return cleanup

    return serve


@pytest.mark.parametrize("placeholder", [None, ""])
def test_partial_failure_raises_with_the_prepared_states(fake_batch, placeholder):
    cleanup = fake_batch([OK, failed(), OK], ["a", placeholder, "c"])
    with pytest.raises(BatchPartialFailure) as error:
        api.q_alchemy_as_qasm_parallel_states(dense_states(3), {}, client=Mock())
    exc = error.value
    assert exc.results == ["a", None, "c"]
    assert exc.summaries == [OK, failed(), OK]
    assert exc.failures == [(1, failed()["status"])]
    assert "1 of 3 states" in str(exc) and "state 1: ERROR" in str(exc)
    # The job completed, so it is cleaned up like any other; nothing is left behind.
    cleanup.assert_called_once()



@pytest.mark.parametrize("error_code", [
    "state_synthesis_failed",  # older compatible adapters
    "no_admissible_candidate",
    "resource_limit",
    "diagonalization_failed",
    "numerical_synthesis_failed",
    "all_candidates_failed",
])
@pytest.mark.parametrize("return_summary", [False, True])
def test_nullable_failure_metrics_are_preserved(fake_batch, error_code, return_summary):
    summary = {**failed(), "fidelity_loss": None, "circuit_depth": None,
               "global_phase": None, "error_code": error_code,
               "failure_stage": "synthesis", "error_message": "synthesis did not converge"}
    fake_batch([OK, summary, OK], ["a", None, "c"])
    # fake_batch replaces configure_job, so no option is negotiated here; this
    # covers how an opted-in service's failed rows come back. The negotiation is
    # covered in test_partial_results_opt_in.py.
    with pytest.raises(BatchPartialFailure) as error:
        api.q_alchemy_as_qasm_parallel_states(
            dense_states(3), {}, client=Mock(),
            return_summary=return_summary)
    assert error.value.results == ["a", None, "c"]
    assert error.value.summaries[1] == summary
    assert error.value.failures == [(1, summary["status"])]


def test_whole_batch_success_is_unchanged(fake_batch):
    fake_batch([OK, OK], ["a", "b"])
    assert api.q_alchemy_as_qasm_parallel_states(dense_states(2), {}, client=Mock()) == ["a", "b"]


def test_failures_identify_what_to_resubmit(fake_batch):
    states = dense_states(5)
    fake_batch([OK, failed("ERROR: a"), OK, OK, failed("ERROR: b")], ["a", None, "c", "d", None])
    with pytest.raises(BatchPartialFailure) as error:
        api.q_alchemy_as_qasm_parallel_states(states, {}, client=Mock())
    retry = [states[i] for i, _ in error.value.failures]
    assert [id(s) for s in retry] == [id(states[1]), id(states[4])]
    # The message says so too, for callers who never catch the exception.
    assert "[states[i] for i, _ in exc.failures]" in str(error.value)


@pytest.mark.parametrize("sparse_type", [coo_matrix, coo_array])
def test_sparse_resubmit_form_works(fake_batch, sparse_type):
    """The docstring's sparse form works for both COO types; coo_matrix can't be indexed directly."""
    states = sparse_type(np.asarray(dense_states(3)))
    fake_batch([OK, failed(), OK], ["a", None, "c"])
    with pytest.raises(BatchPartialFailure) as error:
        api.q_alchemy_as_qasm_parallel_states(states, {}, client=Mock())
    assert "the failed indices are in `exc.failures`" in str(error.value)
    retry = states.tocsr()[[i for i, _ in error.value.failures]]
    assert retry.shape == (1, 8)
    np.testing.assert_allclose(retry.toarray()[0], states.toarray()[1])


def test_message_lists_at_most_three_failures():
    exc = BatchPartialFailure([None] * 5, [failed()] * 5, [(i, "ERROR") for i in range(5)])
    assert "5 of 5 states" in str(exc) and "and 2 more" in str(exc)
    assert "state 3" not in str(exc)


def test_ok_state_without_a_circuit_is_still_an_invalid_response(fake_batch):
    # A status of OK promises a circuit; a missing one is a service bug, not a failed state.
    fake_batch([OK, OK], ["a", ""])
    with pytest.raises(ValueError, match="invalid result"):
        api.q_alchemy_as_qasm_parallel_states(dense_states(2), {}, client=Mock())


def test_mixed_groups_keep_input_order(monkeypatch):
    # Dense and sparse rows go to separate jobs; a failure in one keeps the other's results.
    monkeypatch.setattr(api, "upload_statevector", Mock(return_value=object()))
    monkeypatch.setattr(api, "configure_job", Mock(return_value=object()))
    monkeypatch.setattr(api, "run_job", Mock(side_effect=[
        ([OK, failed()], ["dense0", None]),
        ([OK, OK], ["sparse0", "sparse1"]),
    ]))
    sparse_row = coo_matrix(([1.0], ([0], [3])), shape=(1, 8))
    states = [dense_states(1)[0], sparse_row, dense_states(1)[0], sparse_row]
    with pytest.raises(BatchPartialFailure) as error:
        api.q_alchemy_as_qasm_parallel_states(states, {}, client=Mock())
    assert error.value.results == ["dense0", "sparse0", None, "sparse1"]
    assert error.value.failures == [(2, failed()["status"])]


def test_is_exported_from_the_package():
    assert q_alchemy.BatchPartialFailure is BatchPartialFailure


def test_qiskit_batch_hands_back_gates(monkeypatch):
    qi = pytest.importorskip("q_alchemy.qiskit_integration")
    monkeypatch.setattr(qi, "q_alchemy_as_qasm_parallel_states", Mock(side_effect=BatchPartialFailure(
        [QASM, None], [OK, failed()], [(1, failed()["status"])])))
    with pytest.raises(BatchPartialFailure) as error:
        qi.qiskit_batch_initialize([[0, 1], [1, 0]], labels=["first", "second"])
    gate, missing = error.value.results
    assert gate.label == "first" and gate.num_qubits == 1
    assert missing is None
    assert error.value.failures == [(1, failed()["status"])]


def test_pennylane_batch_hands_back_quantum_functions(monkeypatch):
    pi = pytest.importorskip("q_alchemy.pennylane_integration")
    monkeypatch.setattr(pi, "q_alchemy_as_qasm_parallel_states", Mock(side_effect=BatchPartialFailure(
        [None, QASM], [failed(), OK], [(0, failed()["status"])])))
    with pytest.raises(BatchPartialFailure) as error:
        pi.pennylane_batch_initialize([[0, 1], [1, 0]], wires=[0])
    missing, qfunc = error.value.results
    assert missing is None and callable(qfunc)
