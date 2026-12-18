"""A job view assigns its state only from the engine state it mirrors."""

from __future__ import annotations

import inspect
import re

import pytest

from repository_manager.development import jobs
from repository_manager.development.enums import JobState
from repository_manager.development.jobs import DurableJobView

pytestmark = pytest.mark.spec("RM-GOVERNANCE-R041.4")

FIELDS = {
    "job_id": "job",
    "work_item_id": "wi",
    "request_id": "rq",
    "operation": "build",
    "repository_id": "repo",
    "tenant_id": "tenant",
    "owner_id": "owner",
    "session_id": "session",
    "base_ref": "main",
    "base_sha": "a" * 40,
    "input_digest": "d" * 64,
}


def test_the_view_takes_its_state_from_the_engine_state_and_names_it():
    view = DurableJobView.project("ready", **FIELDS)
    assert view.state is JobState.READY and view.engine_state == "ready"
    with pytest.raises(ValueError):
        DurableJobView.project("unknown", **FIELDS)


def test_a_view_built_from_a_state_records_the_engine_state_it_mirrors():
    view = DurableJobView.model_validate({"state": JobState.FAILED, **FIELDS})
    assert view.engine_state == "failed"


def test_no_function_of_jobs_assigns_a_job_state_but_the_projection():
    source = inspect.getsource(jobs)
    assigned = re.findall(
        r"""update=\{\s*["']state["']|["']state["']\s*:\s*(?:state|JobState)""", source
    )
    assert assigned == []
    assert not [n for n in dir(DurableJobView) if "transition" in n]
