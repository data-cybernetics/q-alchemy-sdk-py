import warnings
import logging
import time
import base64
import json
import hashlib
import inspect
import io
import os
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, UTC
from enum import StrEnum
from typing import List, Tuple, Dict, Optional

from threading import Lock

import httpx
import numpy as np
from packaging.version import Version, InvalidVersion
from scipy import sparse
import pyarrow as pa
import pyarrow.parquet as pq
from httpx import HTTPTransport
from pinexq.client.core import MediaTypes
from pinexq.client.core.hco.upload_action_hco import UploadParameters
from pinexq.client.job_management import enter_jma, Job, ProcessingStep
from pinexq.client.job_management.hcos import WorkDataLink
from pinexq.client.job_management.model import WorkDataQueryParameters, WorkDataFilterParameter, \
    SetTagsWorkDataParameters, JobStates, RapidJobSetupParameters, InputDataSlotParameter

from q_alchemy.job_submission import submit_with_retry
from q_alchemy.utils import nonnegative_integer
from q_alchemy.pyarrow_data import convert_sparse_coo_to_arrow
from q_alchemy.quantum_io_contract import State
from q_alchemy.structured import (
    StructuredState, ExplicitSubspace, ParticleNumberSubspace, ExcitationSubspace,
    SubspaceState, DeterminantState, OperatorState, FermionicState, GroundState, EvolvedState,
)

# 1MB state vectors (16 bytes/amplitude * 2**16 amplitudes = 1048576 bytes)
USE_INLINE_STATE_NUM_QUBITS = 16  # compatibility constant
MAX_INLINE_STATE_BYTES = 1_048_576


def _fits_inline(payload: bytes) -> bool:
    """Bound base64 transport bytes, independent of logical qubit width."""
    return 4 * ((len(payload) + 2) // 3) <= MAX_INLINE_STATE_BYTES

LOG = logging.getLogger(__name__)

class InitializationMethods(StrEnum):
    AUTO = "auto"
    HIERARCHICAL_TUCKER = "hierarchical_tucker"
    ITERATIVE_TUCKER = "iterative_tucker"

@dataclass
class OptParams:
    remove_data: bool = field(default=True)
    max_fidelity_loss: float = field(default=0.0)
    job_tags: List[str] = field(default_factory=list)
    api_key: str | None = field(
        default_factory=lambda: os.getenv("Q_ALCHEMY_API_KEY") or os.getenv("PINEXQ_API_KEY"),
        repr=False,
    )
    host: str = field(default_factory=lambda: os.getenv("Q_ALCHEMY_HOST", "jobs.api.q-alchemy.com"))
    schema: str = field(default="https")
    added_headers: Dict[str, str] = field(default_factory=dict, repr=False)
    job_completion_timeout_sec: int | None = field(default=300)
    # Covers the platform's nightly maintenance, which can refuse submissions for
    # about a quarter of an hour. 0 disables retrying; None retries without limit.
    job_submission_retry_timeout_sec: float | None = field(default=1800)
    basis_gates: List[str] = field(default_factory=lambda: ["u", "cx"])
    assign_data_hash: bool = field(default=True)
    use_research_function: str | None = field(default=None)
    use_qasm3: bool = field(default=False)
    initialization_method: InitializationMethods = field(default=InitializationMethods.AUTO)
    extra_kwargs: dict = field(default_factory=dict)
    # Preparation adapters before 0.4.9 accept sparse Parquet, not State JSON.
    legacy_sparse_transport: bool = field(default=False)
    # Opt in to recoverable row failures on supported multi-state QASM jobs.
    partial_results: bool = field(default=False)

    @classmethod
    def from_dict(cls, env):
        return cls(**{
            k: v for k, v in env.items()
            if k in inspect.signature(cls).parameters
        })


def create_client(opt_params: OptParams):
    if not opt_params.api_key:
        raise ValueError(
            "A Q-Alchemy API key is required. Set Q_ALCHEMY_API_KEY or "
            "PINEXQ_API_KEY, or pass api_key=... in OptParams."
        )

    headers = {"x-api-key": opt_params.api_key}
    headers.update(opt_params.added_headers)

    client = httpx.Client(
        base_url=f"{opt_params.schema}://{opt_params.host}",
        headers=headers,
        timeout=httpx.Timeout(
            timeout=opt_params.job_completion_timeout_sec + 10.0
            if opt_params.job_completion_timeout_sec is not None
            else None,
            connect=10.0
        ),
        transport=HTTPTransport(retries=3)
    )
    return client


def hash_state_vector(buffer: io.BytesIO, opt_params: OptParams):
    warnings.warn("hash_state_vector is deprecated; the SDK manages upload identities internally", DeprecationWarning, stacklevel=2)
    if opt_params.assign_data_hash:
        param_hash = hashlib.md5(buffer.read()).hexdigest()
        buffer.seek(0)
    else:
        param_hash = datetime.now(UTC).timestamp()
    return param_hash


def encode_statevector(state_vector: pa.Table | np.ndarray) -> str:
    warnings.warn("encode_statevector is deprecated; use the SDK state upload API", DeprecationWarning, stacklevel=2)
    return base64.b64encode(_serialize_statevector(state_vector)).decode("ascii")


def _serialize_statevector(state_vector: pa.Table | np.ndarray | dict | list) -> bytes:
    buffer = io.BytesIO()
    if isinstance(state_vector, np.ndarray):
        np.save(buffer, state_vector, allow_pickle=False)
    elif isinstance(state_vector, pa.Table):
        pq.write_table(state_vector, buffer)
    else:
        return json.dumps(state_vector, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return buffer.getvalue()


def _payload_type(payload: bytes) -> str:
    """Identify formats produced by our serializer."""
    if payload.startswith(b"\x93NUMPY"):
        return "numpy_load"
    return "parquet" if payload.startswith(b"PAR1") else "json"


class JobSetupError(RuntimeError):
    """PineXQ created the job, but the SDK could not read it back.

    The job exists and was started, so its input WorkData are kept for it.
    ``job_url`` identifies the job (e.g. for ``Job.from_url``) so it can be
    inspected or deleted.
    """

    def __init__(self, message: str, *, job_url: str | None):
        super().__init__(message)
        self.job_url = job_url


class BatchPartialFailure(RuntimeError):
    """Some states of a batch could not be prepared; the others were.

    Raised instead of returning, so code that treats any failure as a failed
    batch (e.g. retrying the whole batch) keeps working. To keep the states
    that worked, catch it and read the attributes; all lists follow the input
    order:

    * ``results``: one entry per input state, ``None`` where it failed. From
      ``q_alchemy_as_qasm_parallel_states`` these are QASM strings; the Qiskit
      and PennyLane batch helpers put their gates/quantum functions here.
    * ``summaries``: the service's summary for every state; a failed state's
      ``"status"`` says why.
    * ``failures``: ``(index, status)`` for each failed state, e.g. to resubmit
      only ``[states[i] for i, _ in exc.failures]``. That works for a list, a
      NumPy array and a ``scipy.sparse.coo_array``, but a legacy ``coo_matrix``
      cannot be indexed; for any SciPy sparse batch,
      ``states.tocsr()[[i for i, _ in exc.failures]]`` gives the failed rows as
      one sparse batch.
    """

    def __init__(self, results: list, summaries: list[dict], failures: list[tuple[int, str]]):
        shown = "; ".join(f"state {index}: {status}" for index, status in failures[:3])
        more = f"; and {len(failures) - 3} more" if len(failures) > 3 else ""
        super().__init__(
            f"{len(failures)} of {len(results)} states could not be prepared ({shown}{more}). "
            "The prepared states are available on this exception's `results`. "
            # Callers who don't catch this tend to rerun the whole batch, which
            # repeats every state that worked and, since a state's failure
            # usually comes from the state and the options, fails these again.
            "Rather than retrying the whole batch, resubmit only the failed states, "
            "`[states[i] for i, _ in exc.failures]`; the failed indices are in "
            "`exc.failures`. With the same options they are likely to fail the same way."
        )
        self.results = results
        self.summaries = summaries
        self.failures = failures

    def with_results(self, results: list) -> "BatchPartialFailure":
        """The same failure carrying converted results (e.g. gates instead of QASM)."""
        return BatchPartialFailure(results, self.summaries, self.failures)


def _state_failed(summary: dict) -> bool:
    return not str(summary.get("status", "")).startswith("OK")


def create_job_rapidly(job: Job, **kwargs) -> Job:
    """``job.create_and_configure_rapidly(**kwargs)`` that never loses a created job.

    PineXQ creates the job with one request and reads it back with a second. If
    only the read-back fails, ``job.job_hco`` stays unset although the job exists
    and runs, and callers would wrongly conclude that no job was created (and
    delete its inputs). The read-back is retried once; if it still fails,
    :class:`JobSetupError` is raised with the job's URL.
    """
    read_back = getattr(job, "_get_by_link", None)
    if read_back is None:  # not a pinexq Job (e.g. a test double)
        job.create_and_configure_rapidly(**kwargs)
        return job
    created = []

    def remember_link(link):
        created.append(link)
        read_back(link)

    job._get_by_link = remember_link
    try:
        job.create_and_configure_rapidly(**kwargs)
        return job
    except Exception as exc:
        if not created:
            raise  # the create request itself failed: no job exists
        try:
            read_back(created[0])
            return job
        except Exception:
            try:
                job_url = str(created[0].get_url())
            except Exception:
                job_url = None
            raise JobSetupError(
                f"PineXQ created job {job_url or '(URL unavailable)'} but the SDK could not "
                f"read it back: {exc}. The job was started; its input WorkData were kept.",
                job_url=job_url,
            ) from exc
    finally:
        vars(job).pop("_get_by_link", None)


def allow_deletion(wd_link: WorkDataLink) -> None:
    """Mark WorkData deletable, unless it already is.

    Do it right after the upload: the platform stops offering AllowDeletion
    while a job uses the WorkData, and the upload's creator is then the only one
    to send it -- which matters because AllowDeletion is not idempotent. Marking
    only permits deletion; nothing is deleted unless remove_data asks for it.
    """
    try:
        wd = wd_link.navigate()
        if not wd.is_deletable and wd.allow_deletion_action.is_available():
            wd.allow_deletion_action.execute()
    except Exception:
        # A concurrent call sharing the WorkData can race on AllowDeletion.
        LOG.warning("Could not mark WorkData %s deletable.", wd_link.get_url(), exc_info=True)


def upload_statevector(client: httpx.Client, state_vector: pa.Table | np.ndarray, opt_params: OptParams) -> WorkDataLink:
    return _upload_statevector_payload(client, _serialize_statevector(state_vector), opt_params)


def _upload_statevector_payload(client: httpx.Client, payload: bytes, opt_params: OptParams) -> WorkDataLink:
    param_hash = (
        hashlib.md5(payload).hexdigest()
        if opt_params.assign_data_hash else datetime.now(UTC).timestamp()
    )

    sequence_wd_tags = [
        f"Hash={param_hash}",
        "Source=Qiskit-Integration"
    ]
    sequence_wd_tags += opt_params.job_tags
    wd_root = enter_jma(client).work_data_root_link.navigate()

    existing_wd_query = None
    if opt_params.assign_data_hash:
        existing_wd_query = wd_root.query_action.execute(WorkDataQueryParameters(
            Filter=WorkDataFilterParameter(
                TagsByAnd=sequence_wd_tags,
                NameContains=None,
                ShowHidden=None,
                MediaTypeContains=None,
                TagsByOr=None,
                IsKind=None,
                CreatedBefore=None,
                CreatedAfter=None,
                IsDeletable=None,
                IsUsed=None,
                ProducerProcessingStepUrl=None,
            ),
            SortBy=None,
            IncludeRemainingTags=None,
            Pagination=None,
        ))

    if existing_wd_query is None or existing_wd_query.total_entities == 0:
        wd_link = wd_root.upload_action.execute(UploadParameters(
            filename=f"{param_hash}." + {"numpy_load": "npy", "parquet": "parquet", "json": "json"}[_payload_type(payload)],
            binary=payload,
            mediatype=MediaTypes.OCTET_STREAM,
            json=None,
        ))
        wd_link.navigate().edit_tags_action.execute(
            SetTagsWorkDataParameters(Tags=sequence_wd_tags)
        )
        allow_deletion(wd_link)
    else:
        wd_link = existing_wd_query.workdatas[0].self_link

    return wd_link


def populate_opt_params(opt_params: dict | OptParams | None = None, **kwargs) -> OptParams:
    """Return a private ``OptParams``; the caller's object is never modified.

    Keyword overrides must name ``OptParams`` fields: a misspelled option raises
    ``TypeError`` rather than being silently ignored.
    """
    if opt_params is None:
        resolved = OptParams()
    elif isinstance(opt_params, OptParams):
        resolved = deepcopy(opt_params)
    elif isinstance(opt_params, Mapping):
        resolved = OptParams(**opt_params)
    else:
        raise TypeError("opt_params must be OptParams, a mapping, or None")

    if kwargs:
        unknown = sorted(set(kwargs) - {f.name for f in fields(OptParams)})
        if unknown:
            raise TypeError(f"Unknown OptParams option(s): {', '.join(unknown)}")
        resolved = replace(resolved, **kwargs)
    return resolved


def create_processing_input(opt_params: OptParams, statevector_data: WorkDataLink | str,
                            num_states: int = 1, statevector_type: str = "parquet") -> tuple[str, dict[str, float | list[str]]]:
    processing_name = "build_initialization_circuit"
    job_parameters: Dict[str, str | float | int | bool | dict] = {
        "min_fidelity": 1.0 - opt_params.max_fidelity_loss,
        "basis_gates": opt_params.basis_gates,
        "options": {
            "method": opt_params.initialization_method,
            "use_qasm3": opt_params.use_qasm3,
            "opt_params": json.dumps(opt_params.extra_kwargs)
        }
    }

    if isinstance(statevector_data, str):
        processing_name = "build_initialization_circuit_inline"
        job_parameters.update({
            "state_vector": {
               "state_vector_base64":statevector_data,
               "state_vector_type":statevector_type
           }
        })
    elif num_states > 1:
        processing_name = "build_initialization_circuits"
    elif opt_params.use_research_function is not None:
        processing_name = opt_params.use_research_function

    return processing_name, job_parameters

class TimeAwareCache:
    """
    A simple time-based (TTL) in-memory cache.

    Stores key-value pairs with associated timestamps. Items expire
    after a specified time-to-live (TTL), ensuring they are automatically
    invalidated and removed on access if outdated.
    """

    def __init__(self, ttl_seconds: int = 300):
        """
        Initialize the cache with a given TTL.

        Args: ttl_seconds (int): Time-to-live for each cache entry in seconds.
        """
        self._store = {}  # Internal storage for (timestamp, value) tuples
        self.ttl = ttl_seconds
        self.lock = Lock()

    def get(self, key: str) -> Optional[object]:
        """
        Retrieve a value from the cache if it hasn't expired.

        Args: key (str): The key to look up.

        Returns: The cached value if present and valid; otherwise, None.
        """
        item = self._store.get(key)
        if item:
            timestamp, value = item
            if time.monotonic() - timestamp < self.ttl:
                return value

            # Entry has expired; remove it
            del self._store[key]

        return None

    def set(self, key: str, value: object):
        """
        Store a value in the cache with the current timestamp.

        Args: key (str): The key under which to store the value.
              value (object): The value to cache.
        """
        self._store[key] = (time.monotonic(), value)

_step_cache_lock = Lock()

def _release_version(version: str) -> Optional[Version]:
    """The version as a `Version` if it is a final release, else None (dev, pre-release or unparseable)."""
    try:
        parsed = Version(version)
    except (InvalidVersion, TypeError):
        return None
    return None if parsed.is_prerelease else parsed

def from_name(
    client: httpx.Client,
    step_name: str,
    version: str = None
) -> ProcessingStep:
    """Create a ProcessingStep object from an existing name.

    Args:
        client: Create a ProcessingStep object from an existing name.
        step_name: Name of the registered processing step.
        version: Version of the ProcessingStep to be created. If None, the newest
            released version is used; dev and pre-release versions are skipped.

    Returns:
        The newly created processing step as `ProcessingStep` object
    """

    # Attempt to find the processing step
    query_result = ProcessingStep._query_processing_steps(client, step_name, version)

    # Check if at least one result is found
    if len(query_result.processing_steps) == 0:
        # NOTE: no suggestion lookup here — the private helper this used to
        # call (ProcessingStep._processing_steps_by_name) no longer exists in
        # pinexq-client >= 9.7, which turned this error path into a confusing
        # AttributeError that masked the actual problem.
        version_part = f" (version {version})" if version else ""
        raise NameError(
            f"No processing step named '{step_name}'{version_part} is registered "
            f"or visible to this account on {client.base_url}. If the step was "
            f"deployed recently, it may not have been set public yet."
        )

    if version is not None:
        processing_step_hco = query_result.processing_steps[0]
    else:
        # The SDK is the public interface: never hand out dev or pre-release steps.
        releases = [(v, step) for step in query_result.processing_steps
                    if (v := _release_version(step.version)) is not None]
        if not releases:
            raise NameError(
                f"Processing step '{step_name}' has no released version on {client.base_url}, "
                f"only: {', '.join(str(step.version) for step in query_result.processing_steps)}."
            )
        # Newest first. Compare as versions, not strings: as text "0.10.0" sorts below "0.9.0".
        newest_first = sorted(releases, key=lambda pair: pair[0], reverse=True)
        processing_step_hco = newest_first[0][1]

    return ProcessingStep.from_hco(processing_step_hco)

def find_processing_step(client, processing_name):
    # ProcessingStep objects retain their HTTP client. Keep the cache on that
    # client so accounts cannot share lookups and a global cache cannot retain
    # closed clients. Callers should use a new client when changing accounts.
    with _step_cache_lock:
        cache = getattr(client, "_qalchemy_step_cache", None)
        if cache is None:
            cache = TimeAwareCache(ttl_seconds=300)
            client._qalchemy_step_cache = cache
    step_key = str(client.base_url) + '/' + processing_name
    with cache.lock:
        step = cache.get(step_key)
        if step is None:
            step = from_name(client=client, step_name=processing_name, version=None)
            cache.set(step_key, step)
        return step


def _require_structured_step(client, name):
    """Refuse older adapters before uploading a recipe or submitting a batch."""
    _check_recipe_version(find_processing_step(client, name), name, "0.5.0")


def _check_recipe_version(step, name, minimum):
    """Check the actual selected (including pinned) step before any upload."""
    selected = getattr(step, "processing_step_hco", None)
    version = _release_version(getattr(selected, "version", ""))
    if version is None or version < Version(minimum):
        raise RuntimeError(f"Structured states require {name} version {minimum} or later")


def _check_structured_target(client, options, payload):
    if options.use_research_function is None:
        name = "build_initialization_circuit_inline" if _fits_inline(payload) else "build_initialization_circuit"
        _require_structured_step(client, name)


def _enable_batch_partial_results(step, parameters: dict) -> None:
    """Only send the option when the selected batch step advertises it."""
    _require_batch_partial_results(step)
    parameters["options"]["partial_results"] = True


def _require_batch_partial_results(step) -> None:
    """Raise unless the step's parameter schema has a boolean options.partial_results.

    The answer is kept on the step object, which find_processing_step caches, so
    a run of calls fetches the schema once per cache period rather than per job.
    vars() rather than getattr, so a Mock step in tests is not taken as checked.
    """
    if vars(step).get("_qalchemy_partial_results_supported", False):
        return
    hco = step.self_link().navigate()
    raw_schema = getattr(hco, "parameter_schema", None)
    try:
        schema = json.loads(raw_schema) if isinstance(raw_schema, str) else raw_schema
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Cannot verify QASM batch partial-results support.") from exc

    def resolve(node):
        seen = set()
        while isinstance(node, dict) and "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#/") or ref in seen:
                return None
            seen.add(ref)
            node = schema
            for part in ref[2:].split("/"):
                if not isinstance(node, dict):
                    return None
                node = node.get(part.replace("~1", "/").replace("~0", "~"))
        return node

    def property_of(node, name):
        node = resolve(node)
        props = node.get("properties") if isinstance(node, dict) else None
        return props.get(name) if isinstance(props, dict) else None

    option = property_of(property_of(schema, "options"), "partial_results")
    if not isinstance(resolve(option), dict) or resolve(option).get("type") != "boolean":
        raise RuntimeError(
            "The selected QASM batch step does not advertise partial_results; "
            "upgrade the preparation service or disable partial_results."
        )
    step._qalchemy_partial_results_supported = True


def configure_job(
    client: httpx.Client,
    opt_params: OptParams,
    statevector_data: WorkDataLink | str,
    num_states: int = 1,
    statevector_type: str = "parquet",
) -> Job:
    processing_name, inner_job_parameters = create_processing_input(
        opt_params, statevector_data, num_states, statevector_type
    )
    step = find_processing_step(client, processing_name)
    if opt_params.partial_results and processing_name == "build_initialization_circuits":
        _enable_batch_partial_results(step, inner_job_parameters)

    # job_parameters
    if isinstance(statevector_data, WorkDataLink):
        job_parameters = RapidJobSetupParameters(
            Name=f'Execute Transformation ({datetime.now()})',
            Parameters=json.dumps(inner_job_parameters),
            ProcessingStepUrl=str(step.self_link().get_url()),
            Tags=["SDK", "WorkDataLink"],
            AllowOutputDataDeletion=True,
            Start=True,
            InputDataSlots=[
                InputDataSlotParameter(
                    Index=0,
                    WorkDataUrls=[str(statevector_data.get_url())]
                )
            ]
        )
    else:
        job_parameters = RapidJobSetupParameters(
            Name=f'Execute Transformation ({datetime.now()})',
            Parameters=json.dumps(inner_job_parameters),
            ProcessingStepUrl=str(step.self_link().get_url()),
            Tags=["SDK", "InLine"],
            AllowOutputDataDeletion=True,
            Start=True
        )

    # create_and_... does not unpack job_parameters (for later pinexqq-client)
    # create_job_rapidly keeps a created job whose read-back failed: it raises
    # JobSetupError, which submit_with_retry does not retry, so a job that
    # exists and runs is never submitted a second time.
    return submit_with_retry(
        lambda: create_job_rapidly(
            Job(client=client),
            name=job_parameters.name,
            tags=job_parameters.tags,
            processing_step_url=step.self_link(), #needs the ProcessingStepLink itself
            start=job_parameters.start,
            parameters=job_parameters.parameters,
            allow_output_data_deletion=job_parameters.allow_output_data_deletion, #misleading keyword name, also does not match
            input_data_slots=job_parameters.input_data_slots,
        ),
        timeout_s=opt_params.job_submission_retry_timeout_sec,
    )

def extract_result(job: Job):
    # the inline job returns [str, dict], while the dataslot job returns dict only...
    # and the batch job returns None!
    res = job.refresh().get_result()
    match res: # should we figure out the cases in some other way?
        case None:
            result_wd = [
                    wd for s in job.get_output_data_slots()
                    for wd in s.assigned_workdatas if wd.name == "summaries.json"
                ][0]
            if result_wd.size_in_bytes > 0:
                result_str: str = result_wd.download_link.download().decode("utf-8")
                result_list = json.loads(result_str)
            else:
                raise IOError("Q-Alchemy API call failed for unknown reasons.")
            qasm_wd = [
                    wd for s in job.get_output_data_slots()
                    for wd in s.assigned_workdatas if wd.name == "qasm_circuit.qasm" #should probably be .json. oops.
                ][0]
            if qasm_wd.size_in_bytes > 0:
                qasm_str: str = qasm_wd.download_link.download().decode("utf-8")
                qasm_list = json.loads(qasm_str)
            else:
                raise IOError("Q-Alchemy API call failed for unknown reasons.")
            return result_list, qasm_list
        case [qasm, result_summary]:
            if result_summary["status"].startswith("OK"):
                return result_summary, qasm
            else:
                raise IOError("Q-Alchemy API call failed for unknown reasons.")
        case dict():
            result_summary = res
            if result_summary["status"].startswith("OK"):
                qasm_wd = [
                    wd for s in job.get_output_data_slots()
                    for wd in s.assigned_workdatas if wd.name == "qasm_circuit.qasm"
                ][0]
                if qasm_wd.size_in_bytes > 0:
                    qasm: str = qasm_wd.download_link.download().decode("utf-8")
                else:
                    raise IOError("Q-Alchemy API call failed for unknown reasons.")
            else:
                raise IOError(f"Q-Alchemy API call failed. Reason: {result_summary['status']}.")
            return result_summary, qasm
        case _:
            raise IOError("Unknown return value.")


def delete_job_with_data(job: Job) -> None:
    """Delete the job, its output WorkData and its uploaded input WorkData.

    Data lineage fixes the order: output WorkData must go before the job that
    produced it, and input WorkData only once no job uses it. So
    delete_with_associated handles the outputs and the job, and the inputs go
    afterwards -- here rather than in delete_with_associated, which would warn
    about every input another job still uses (state uploads are shared by hash);
    those are left for that job's clean-up.

    Uploads are marked deletable when they are made. An input uploaded before
    that was done can only be marked now, once the job no longer uses it.
    """
    job.refresh()
    inputs = [wd.self_link for slot in job.job_hco.input_dataslots for wd in slot.selected_workdatas]
    job.delete_with_associated(
        delete_subjobs_with_data=True,
        delete_input_workdata=False,
        delete_output_workdata=True,
    )
    for link in inputs:
        allow_deletion(link)
        try:
            wd = link.navigate()
            if wd.delete_action.is_available():
                wd.delete_action.execute()
            else:
                LOG.info("Input WorkData %s is still in use; leaving it.", link.get_url())
        except Exception:
            # A concurrent call sharing the upload can delete it first.
            LOG.warning("Could not delete input WorkData %s.", link.get_url(), exc_info=True)


def clean_up_job(job: Job, opt_params: OptParams) -> None:
    if opt_params.remove_data:
        delete_job_with_data(job)


def _validate_initialization_result(result, expected_states):
    summaries, circuits = result
    if expected_states == 1 and isinstance(summaries, dict) and isinstance(circuits, str):
        summaries, circuits = [summaries], [circuits]
    if (not isinstance(summaries, list) or not isinstance(circuits, list)
            or len(summaries) != expected_states or len(circuits) != expected_states):
        raise ValueError("State-preparation service returned an unexpected batch size or format")
    for summary, circuit in zip(summaries, circuits):
        if not isinstance(summary, dict):
            raise ValueError("State-preparation service returned an invalid result")
        if expected_states > 1 and _state_failed(summary):
            # A batch job completes even when some states fail: the summary
            # says why, and the circuit is null (or ""). The caller reports it
            # as a BatchPartialFailure, after the job is cleaned up as usual.
            continue
        if _state_failed(summary) or not isinstance(circuit, str) or not circuit.strip():
            raise ValueError("State-preparation service returned an invalid result")


def run_job(job: Job, opt_params: OptParams, timeout_s: float, *, expected_states: int = 1):
    """Retrieve and validate before cleanup; preserve recoverable failures.

    A wait timeout does not cancel execution. On failure the original exception
    exposes ``initialization_job`` for diagnosis/retry with this function.
    Successful results remain cached on that job when cleanup needs a retry.
    """
    try:
        result = vars(job).get("_qalchemy_initialization_result")
        if result is None:
            job.wait_for_state(state=JobStates.completed, polling_interval_s=0.25, timeout_s=timeout_s)
            result = extract_result(job)
            _validate_initialization_result(result, expected_states)
            job._qalchemy_initialization_result = result
    except BaseException as exc:
        exc.initialization_job = job
        # URL remains usable with Job.from_url after an SDK-owned client closes.
        try:
            exc.initialization_job_url = job.self_link().get_url()
        except Exception:
            pass
        try:
            terminal_failure = job.get_state() in (JobStates.error, JobStates.canceled)
        except Exception:
            terminal_failure = False
        if terminal_failure:
            try:
                clean_up_job(job, opt_params)
            except Exception:
                LOG.warning("Could not clean up the failed Q-Alchemy job.", exc_info=True)
        else:
            LOG.warning("Initialization job and data preserved for diagnosis and retry.")
        raise
    if not vars(job).get("_qalchemy_initialization_cleaned", False):
        try:
            clean_up_job(job, opt_params)
            if opt_params.remove_data:
                job._qalchemy_initialization_cleaned = True
        except Exception:
            LOG.warning("Initialization succeeded but cleanup failed; result retained.", exc_info=True)
    return result


def q_alchemy_as_qasm(
        state_vector: StructuredState | State | List[complex] | np.ndarray | sparse.sparray,
        opt_params: dict | OptParams | None = None,
        client: httpx.Client | None = None,
        return_summary=False,
        **kwargs
) -> str | Tuple[str, dict]:
    """Prepare a state through the service.

    StructuredState recipes are transmitted as JSON and resolved by the
    preparation service. A bare operator needs an explicit reference.

    With ``return_summary=True``, AUTO's ``fidelity_requirement_met`` reports
    QTucker's decision independently of execution ``status``. False means best
    effort; missing/None means unavailable (older services or pinned methods).
    ``fidelity_loss`` is an estimate, not a simulated verification.
    """
    opt_params: OptParams = populate_opt_params(opt_params, **kwargs)
    owns_client = client is None
    client = client if client is not None else create_client(opt_params)
    try:
        return _q_alchemy_as_qasm(state_vector, opt_params, client, return_summary)
    finally:
        # A caller-supplied client belongs to the caller and is left open.
        if owns_client:
            client.close()


def _q_alchemy_as_qasm(
        state_vector: StructuredState | State | List[complex] | np.ndarray | sparse.sparray,
        opt_params: OptParams,
        client: httpx.Client,
        return_summary: bool,
) -> str | Tuple[str, dict]:
    payload, _ = _prepare_statevector(state_vector, legacy_sparse_transport=opt_params.legacy_sparse_transport)
    if isinstance(state_vector, StructuredState):
        _check_structured_target(client, opt_params, payload)
    return _run_prepared_statevector(payload, opt_params, client, return_summary)


def _maybe_make_sparse_row(vector: np.ndarray):
    """Use QTucker's 10% density/early-exit rule, with lossless transport.

    Mirrors ``SparseMixin._maybe_make_sparse_triplet`` / its backend density
    check (QTucker 0.2.15), but uses eps_mass=0: no nonzero amplitude is dropped
    in the SDK. Compilation/approximation policy stays with QTucker. Scanning
    uses bounded blocks and avoids constructing COO indices for dense inputs.
    """
    limit = (vector.size + 9) // 10  # ceil(0.1 * size), without float rounding
    nnz = 0
    for start in range(0, vector.size, 1 << 20):
        nnz += np.count_nonzero(vector[start:start + (1 << 20)])
        if nnz > limit:
            return None
    return sparse.coo_matrix(vector.reshape(1, -1))


def _transport_dtype(dtype: np.dtype) -> np.dtype:
    """Storage the service supports, chosen independently of the state's density.

    Half precision widens to float32; extended precision (longdouble,
    clongdouble) becomes float64/complex128, the precision the service computes
    in. Other numeric dtypes are kept (integers and booleans are promoted later,
    exactly as before).
    """
    dtype = np.dtype(dtype)
    if dtype.kind == "f" and dtype.itemsize < 4:
        return np.dtype(np.float32)
    if dtype.kind == "f" and dtype.itemsize > 8:
        return np.dtype(np.float64)
    if dtype.kind == "c" and dtype.itemsize > 16:
        return np.dtype(np.complex128)
    return dtype


def _require_preparable_width(length: int) -> None:
    if not length or length & (length - 1):
        raise ValueError(
            f"The state vector is not a power of two. "
            f"The length of the state vector is {length}."
        )
    if length < 2:
        raise ValueError("Preparation requires at least one qubit (a state of length 2 or more)")


def _require_one_state(shape) -> None:
    """Accept (N,), (1, N) or (N, 1); never flatten a batch into one longer state."""
    if sum(1 for extent in shape if extent != 1) > 1:
        raise ValueError(
            f"Expected one state vector, got an array of shape {tuple(shape)}. "
            "To prepare several states, pass them to q_alchemy_as_qasm_parallel_states, "
            "one state per row or list item."
        )


def _state_row(state_vector):
    """Validate width and choose a transport representation once per state."""
    if isinstance(state_vector, StructuredState):
        return state_vector
    if isinstance(state_vector, State):
        if state_vector.num_qubits < 1:
            raise ValueError("Preparation requires at least one qubit")
        if state_vector.indices is not None:
            return state_vector
        state_vector = np.asarray(state_vector.amplitudes, dtype=state_vector.dtype)
    if (hasattr(state_vector, "label_iter") or hasattr(state_vector, "to_label")
            or type(state_vector).__name__ in ("PauliProduct", "PauliHamiltonian", "PauliOperator")):
        raise TypeError("Wrap the operator in OperatorState with an explicit reference")
    if sparse.issparse(state_vector):
        _require_one_state(state_vector.shape)
        row = sparse.coo_matrix(state_vector.reshape(1, -1))
        row = row.astype(_transport_dtype(row.dtype), copy=False)
    else:
        vector = np.asarray(state_vector)
        _require_one_state(vector.shape)
        vector = vector.reshape(-1)
        if vector.dtype.kind not in "buifc":
            raise ValueError("State amplitudes must be numeric")
        vector = vector.astype(_transport_dtype(vector.dtype), copy=False)
        row = vector.reshape(1, -1)
    _require_preparable_width(row.shape[1])
    if sparse.issparse(row):
        return row  # Caller already chose sparse storage: never scan or densify.
    sparse_row = _maybe_make_sparse_row(vector)
    return row if sparse_row is None else sparse_row


def _row_qubits(row):
    return row.num_qubits if isinstance(row, (State, StructuredState)) else int(row.shape[1]).bit_length() - 1


def _sparse_wire_rows(matrix):
    if isinstance(matrix, (State, StructuredState)):
        return [matrix.to_dict()]
    if isinstance(matrix, list):
        return [state for row in matrix for state in _sparse_wire_rows(row)]
    # Canonicalize once on the client before constructing the unique-index
    # State contract. Explicit zero entries do not contribute to the state.
    states = matrix.tocsr(copy=True)
    states.sum_duplicates()
    states.eliminate_zeros()
    n = _row_qubits(states)
    result = []
    for row in range(states.shape[0]):
        start, stop = states.indptr[row:row + 2]
        result.append(State.sparse(
            num_qubits=n, indices=states.indices[start:stop],
            amplitudes=states.data[start:stop],
        ).to_dict())
    return result


def _transport_data(matrix, *, legacy_sparse_transport=False):
    if isinstance(matrix, np.ndarray):
        return matrix
    if legacy_sparse_transport:
        if isinstance(matrix, StructuredState) or (
                isinstance(matrix, list) and any(isinstance(x, StructuredState) for x in matrix)):
            raise ValueError("Structured states require JSON. Disable legacy_sparse_transport.")
        if isinstance(matrix, (State, list)):
            rows = matrix if isinstance(matrix, list) else [matrix]
            converted = []
            for row in rows:
                if isinstance(row, State):
                    if row.num_qubits >= 63:
                        raise ValueError("Legacy sparse transport cannot represent 63 or more qubits; use State JSON")
                    row = sparse.coo_matrix((np.asarray(row.amplitudes, dtype=row.dtype), ([0] * len(row.indices), row.indices)),
                                            shape=(1, 1 << row.num_qubits))
                converted.append(row)
            matrix = sparse.vstack(converted, format="coo")
        return convert_sparse_coo_to_arrow(matrix.tocoo())
    rows = _sparse_wire_rows(matrix)
    return rows[0] if len(rows) == 1 else rows


def _prepare_statevector(state_vector, *, legacy_sparse_transport=False) -> tuple[bytes, int]:
    """Validate/select/serialize once, even when option sets share a state."""
    matrix = _state_row(state_vector)
    return _serialize_statevector(_transport_data(matrix, legacy_sparse_transport=legacy_sparse_transport)), _row_qubits(matrix)


def _run_prepared_statevector(
    payload: bytes,
    opt_params: OptParams,
    client: httpx.Client,
    return_summary: bool,
    inline_payload: str | None = None,
) -> str | Tuple[str, dict]:
    if not _fits_inline(payload) or opt_params.use_research_function is not None:
        statevector_data = _upload_statevector_payload(client, payload, opt_params)
    else:
        statevector_data = inline_payload if inline_payload is not None else base64.b64encode(payload).decode("ascii")

    job_timeout = (
        opt_params.job_completion_timeout_sec
        if opt_params.job_completion_timeout_sec is not None
        else 24 * 60 * 60
    )

    job = configure_job(
        client=client,
        opt_params=opt_params,
        statevector_data=statevector_data,
        statevector_type=_payload_type(payload),
    )

    result_summary, qasm = run_job(job, opt_params, job_timeout)

    if return_summary:
        return qasm, result_summary

    return qasm


def q_alchemy_as_qasm_parallel(state_vector: StructuredState | State | List[complex] | np.ndarray | sparse.sparray,
                                opt_params: List[dict | OptParams], client: httpx.Client | None = None,
                                return_summary=False, *, max_workers: int = 4):
    """Run option sets concurrently, preserving order and propagating failures.

    At most ``max_workers`` jobs run concurrently. Serialization is shared, but
    each job retains its own upload/cleanup lifecycle. A supplied client remains
    caller-owned; otherwise each worker opens and closes its own client.
    """
    if nonnegative_integer(max_workers, "max_workers") == 0:
        raise ValueError("max_workers must be positive")
    options = [populate_opt_params(opt) for opt in opt_params]
    if not options:
        return []
    # Select once; mixed old/new adapter options serialize at most two formats.
    matrix = _state_row(state_vector)
    prepared = {}
    for legacy in {opt.legacy_sparse_transport for opt in options}:
        payload = _serialize_statevector(_transport_data(matrix, legacy_sparse_transport=legacy))
        inline = base64.b64encode(payload).decode("ascii") if _fits_inline(payload) else None
        prepared[legacy] = payload, inline

    def run(opt):
        payload, inline_payload = prepared[opt.legacy_sparse_transport]
        worker_client = client if client is not None else create_client(opt)
        try:
            if isinstance(matrix, StructuredState):
                _check_structured_target(worker_client, opt, payload)
            return _run_prepared_statevector(
                payload, opt, worker_client, return_summary, inline_payload
            )
        finally:
            if client is None:
                worker_client.close()

    with ThreadPoolExecutor(max_workers=min(max_workers, len(options))) as executor:
        futures = [executor.submit(run, opt) for opt in options]
        try:
            return [future.result() for future in futures]
        except BaseException:
            # Running jobs finish their normal cleanup; queued work need not run.
            for future in futures:
                future.cancel()
            raise


def q_alchemy_as_qasm_parallel_states(
        state_vector: List[StructuredState | State | List[complex] | np.ndarray | sparse.sparray] | sparse.sparray,
        opt_params: dict | OptParams,
        client: httpx.Client | None = None,
        return_summary=False,
        **kwargs
) -> list[str] | tuple[list[str], list[dict]]:
    """Run QAlchemy on a set of states.

    Note that the circuit's global phase is included both in the return summary and in the QASM;
    in the latter, if the circuit is a QASM2, the gphase is included as a comment.

    Results are lists even for a one-state batch. With ``return_summary=True``,
    AUTO summaries expose ``fidelity_requirement_met`` independently of execution
    ``status``; fidelity loss is an initializer estimate, not a simulation.

    Set ``OptParams(partial_results=True)`` to request recoverable row failures
    from a compatible multi-state QASM service. The default does not request
    partial results. If the service returns failed rows, :class:`BatchPartialFailure`
    carries the surviving circuits (``None`` for failed rows), all summaries,
    and failure indices with reasons. A failed service job still raises normally.
    This option does not recover a failed transport group or single-state job.
    """

    opt_params: OptParams = populate_opt_params(opt_params, **kwargs)
    owns_client = client is None
    client = client if client is not None else create_client(opt_params)
    try:
        return _q_alchemy_as_qasm_parallel_states(
            state_vector, opt_params, client, return_summary
        )
    finally:
        # A caller-supplied client belongs to the caller and is left open.
        if owns_client:
            client.close()


def _q_alchemy_as_qasm_parallel_states(
        state_vector: List[StructuredState | State | List[complex] | np.ndarray | sparse.sparray] | sparse.sparray,
        opt_params: OptParams,
        client: httpx.Client,
        return_summary: bool,
) -> list[str] | tuple[list[str], list[dict]]:
    # A file has one representation. Split mixed batches into compatible
    # groups, then restore the caller's order. Sparse rows never become dense.
    groups = [
        (indices, _transport_data(matrix, legacy_sparse_transport=opt_params.legacy_sparse_transport))
        for indices, matrix in _batch_state_groups(state_vector)
    ]
    # Check before anything is uploaded. configure_job checks too, but only after
    # the upload: a refusal there leaves the states in the account, and in a
    # mixed batch an earlier group's job has already run and used quota.
    for indices, data in groups:
        first = data[0] if isinstance(data, list) else data
        if isinstance(first, dict) and first.get("representation") == "structured":
            if len(indices) > 1:
                _require_structured_step(client, "build_initialization_circuits")
            elif opt_params.use_research_function is None:
                _require_structured_step(client, "build_initialization_circuit")
    if opt_params.partial_results and any(len(indices) > 1 for indices, _ in groups):
        _require_batch_partial_results(find_processing_step(client, "build_initialization_circuits"))
    qasm_results = [None] * sum(len(indices) for indices, _ in groups)
    summary_results = [None] * len(qasm_results)
    for indices, matrix in groups:
        qasms, summaries = _run_state_batch(matrix, opt_params, client, num_states=len(indices))
        for index, qasm, summary in zip(indices, qasms, summaries):
            qasm_results[index] = qasm
            summary_results[index] = summary
    failures = [(index, str(summary.get("status", ""))) for index, summary in enumerate(summary_results)
                if _state_failed(summary)]
    if failures:
        for index, _ in failures:
            qasm_results[index] = None  # never hand a placeholder ("" or null) onwards
        raise BatchPartialFailure(qasm_results, summary_results, failures)
    return (qasm_results, summary_results) if return_summary else qasm_results


def _batch_state_groups(state_vector):
    """Select every row before any upload; preserve sparse batches wholesale."""
    if sparse.issparse(state_vector):
        if state_vector.ndim != 2 or state_vector.shape[0] == 0:
            raise ValueError("Expected a nonempty batch of state rows")
        _require_preparable_width(state_vector.shape[1])
        batch = state_vector.tocoo()
        return [(list(range(batch.shape[0])), batch.astype(_transport_dtype(batch.dtype), copy=False))]

    rows = list(state_vector)
    if not rows:
        raise ValueError("Expected a nonempty batch of state rows")
    groups = {}
    width = None
    for index, state in enumerate(rows):
        row = _state_row(state)
        if width is not None and _row_qubits(row) != width:
            raise ValueError("All states in a batch must have the same width")
        width = _row_qubits(row)
        if isinstance(row, StructuredState):
            key = (True, "structured")
        else:
            is_sparse = sparse.issparse(row) or isinstance(row, State)
            key = (is_sparse, row.dtype if isinstance(row, State) else row.dtype.name)
        indices, selected = groups.setdefault(key, ([], []))
        indices.append(index)
        selected.append(row)

    result = []
    for (is_sparse, _dtype), (indices, selected) in groups.items():
        if not indices:
            continue
        if is_sparse:
            if any(isinstance(row, (State, StructuredState)) for row in selected):
                matrix = selected
            else:
                matrix = sparse.vstack(selected, format="coo")
        elif isinstance(state_vector, np.ndarray) and state_vector.ndim == 2 and len(indices) == len(rows):
            matrix = state_vector  # Do not copy an already dense batch.
        else:
            matrix = np.concatenate(selected, axis=0)
        result.append((indices, matrix))
    return result


def _run_state_batch(data, opt_params, client, *, num_states):
    statevector_data = upload_statevector(client, data, opt_params)

    job_timeout = (
        opt_params.job_completion_timeout_sec
        if opt_params.job_completion_timeout_sec is not None
        else 24 * 60 * 60
    )

    job = configure_job(
        client=client,
        opt_params=opt_params,
        statevector_data=statevector_data,
        num_states=num_states
    )

    result_summary_list, qasm_list = run_job(job, opt_params, job_timeout, expected_states=num_states)

    # One uploaded state uses the single-state service, whose response is a
    # string and dict. Preserve this batch API's list contract for every size.
    if num_states == 1 and isinstance(qasm_list, str) and isinstance(result_summary_list, dict):
        qasm_list = [qasm_list]
        result_summary_list = [result_summary_list]

    if (not isinstance(qasm_list, list) or not isinstance(result_summary_list, list)
            or len(qasm_list) != num_states or len(result_summary_list) != num_states):
        raise ValueError("State-preparation service returned an unexpected batch size or format")
    return qasm_list, result_summary_list
