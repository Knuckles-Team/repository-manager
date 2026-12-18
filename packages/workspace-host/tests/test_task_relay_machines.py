"""The task-run and relay-process machines: a test per edge and per refused pair, the ontology and the specification."""

from __future__ import annotations

import pytest
from glebe_connector.errors import RELAY_STATE_ILLEGAL, TASK_STATE_ILLEGAL, Refusal
from glebe_connector.processes import relay_machine, task_machine
from glebe_connector.processes.relay_machine import RelayEvent, RelayState
from glebe_connector.processes.task_machine import TaskEvent, TaskState
from support import ontology, spec_tables


# spec: RM-WORKSPACE-PROCESSES-R001.1
@pytest.mark.parametrize(
    ("source", "event", "target"),
    [
        (TaskState.QUEUED, TaskEvent.SLOT_GRANTED, TaskState.RUNNING),
        (TaskState.QUEUED, TaskEvent.START_FAILED, TaskState.FAILED),
        (TaskState.QUEUED, TaskEvent.CANCEL, TaskState.CANCELLED),
        (TaskState.RUNNING, TaskEvent.EXIT_ZERO, TaskState.SUCCEEDED),
        (TaskState.RUNNING, TaskEvent.EXIT_NON_ZERO, TaskState.FAILED),
        (TaskState.RUNNING, TaskEvent.TIMED_OUT, TaskState.FAILED),
        (TaskState.RUNNING, TaskEvent.CANCEL, TaskState.CANCELLED),
    ],
    ids=[
        "queued_slot_granted",
        "queued_start_failed",
        "queued_cancel",
        "running_exit_zero",
        "running_exit_non_zero",
        "running_timed_out",
        "running_cancel",
    ],
)
def test_task_edge(source, event, target):
    assert task_machine.transition(source, event) is target


# spec: RM-WORKSPACE-PROCESSES-R001.1
@pytest.mark.parametrize(
    ("source", "event"),
    [
        (TaskState.QUEUED, TaskEvent.EXIT_ZERO),
        (TaskState.QUEUED, TaskEvent.EXIT_NON_ZERO),
        (TaskState.QUEUED, TaskEvent.TIMED_OUT),
        (TaskState.RUNNING, TaskEvent.SLOT_GRANTED),
        (TaskState.RUNNING, TaskEvent.START_FAILED),
        (TaskState.SUCCEEDED, TaskEvent.SLOT_GRANTED),
        (TaskState.SUCCEEDED, TaskEvent.START_FAILED),
        (TaskState.SUCCEEDED, TaskEvent.CANCEL),
        (TaskState.SUCCEEDED, TaskEvent.EXIT_ZERO),
        (TaskState.SUCCEEDED, TaskEvent.EXIT_NON_ZERO),
        (TaskState.SUCCEEDED, TaskEvent.TIMED_OUT),
        (TaskState.FAILED, TaskEvent.SLOT_GRANTED),
        (TaskState.FAILED, TaskEvent.START_FAILED),
        (TaskState.FAILED, TaskEvent.CANCEL),
        (TaskState.FAILED, TaskEvent.EXIT_ZERO),
        (TaskState.FAILED, TaskEvent.EXIT_NON_ZERO),
        (TaskState.FAILED, TaskEvent.TIMED_OUT),
        (TaskState.CANCELLED, TaskEvent.SLOT_GRANTED),
        (TaskState.CANCELLED, TaskEvent.START_FAILED),
        (TaskState.CANCELLED, TaskEvent.CANCEL),
        (TaskState.CANCELLED, TaskEvent.EXIT_ZERO),
        (TaskState.CANCELLED, TaskEvent.EXIT_NON_ZERO),
        (TaskState.CANCELLED, TaskEvent.TIMED_OUT),
    ],
    ids=[
        "queued_exit_zero",
        "queued_exit_non_zero",
        "queued_timed_out",
        "running_slot_granted",
        "running_start_failed",
        "succeeded_slot_granted",
        "succeeded_start_failed",
        "succeeded_cancel",
        "succeeded_exit_zero",
        "succeeded_exit_non_zero",
        "succeeded_timed_out",
        "failed_slot_granted",
        "failed_start_failed",
        "failed_cancel",
        "failed_exit_zero",
        "failed_exit_non_zero",
        "failed_timed_out",
        "cancelled_slot_granted",
        "cancelled_start_failed",
        "cancelled_cancel",
        "cancelled_exit_zero",
        "cancelled_exit_non_zero",
        "cancelled_timed_out",
    ],
)
def test_task_refusal_of_every_other_pair(source, event):
    with pytest.raises(Refusal) as refused:
        task_machine.transition(source, event)
    assert refused.value.code == TASK_STATE_ILLEGAL


# spec: RM-WORKSPACE-HOST-R009.4
def test_the_ontology_declares_the_task_machine_of_the_code():
    states, edges = ontology.declared("TaskMachine")
    assert states == {state.value for state in TaskState}
    assert edges == {
        (source.value, event.value, target.value)
        for (source, event), target in task_machine.EDGES.items()
    }


# spec: RM-WORKSPACE-HOST-R009.4
def test_the_task_table_equals_the_specification():
    assert spec_tables.table("task") == {
        (source.value, event.value, target.value)
        for (source, event), target in task_machine.EDGES.items()
    }
    assert task_machine.INITIAL is TaskState.QUEUED
    assert {s.value for s in task_machine.TERMINALS} == {
        "Succeeded",
        "Failed",
        "Cancelled",
    }


# spec: RM-WORKSPACE-PROCESSES-R001.1
@pytest.mark.parametrize(
    ("source", "event", "target"),
    [
        (RelayState.STARTING, RelayEvent.SPAWNED, RelayState.RUNNING),
        (RelayState.STARTING, RelayEvent.CRASHED_WITH_BUDGET, RelayState.BACKOFF),
        (RelayState.STARTING, RelayEvent.CRASHED_NO_BUDGET, RelayState.FAILED),
        (RelayState.STARTING, RelayEvent.STOP_REQUESTED, RelayState.STOPPED),
        (RelayState.RUNNING, RelayEvent.CRASHED_WITH_BUDGET, RelayState.BACKOFF),
        (RelayState.RUNNING, RelayEvent.CRASHED_NO_BUDGET, RelayState.FAILED),
        (RelayState.RUNNING, RelayEvent.STOP_REQUESTED, RelayState.STOPPED),
        (RelayState.BACKOFF, RelayEvent.BACKOFF_ELAPSED, RelayState.STARTING),
        (RelayState.BACKOFF, RelayEvent.STOP_REQUESTED, RelayState.STOPPED),
        (RelayState.FAILED, RelayEvent.CLIENT_OPENED, RelayState.STARTING),
        (RelayState.FAILED, RelayEvent.STOP_REQUESTED, RelayState.STOPPED),
    ],
    ids=[
        "starting_spawned",
        "starting_crashed_with_budget",
        "starting_crashed_no_budget",
        "starting_stop_requested",
        "running_crashed_with_budget",
        "running_crashed_no_budget",
        "running_stop_requested",
        "backoff_backoff_elapsed",
        "backoff_stop_requested",
        "failed_client_opened",
        "failed_stop_requested",
    ],
)
def test_relay_edge(source, event, target):
    assert relay_machine.transition(source, event) is target


# spec: RM-WORKSPACE-PROCESSES-R001.1
@pytest.mark.parametrize(
    ("source", "event"),
    [
        (RelayState.STARTING, RelayEvent.BACKOFF_ELAPSED),
        (RelayState.STARTING, RelayEvent.CLIENT_OPENED),
        (RelayState.RUNNING, RelayEvent.SPAWNED),
        (RelayState.RUNNING, RelayEvent.BACKOFF_ELAPSED),
        (RelayState.RUNNING, RelayEvent.CLIENT_OPENED),
        (RelayState.BACKOFF, RelayEvent.SPAWNED),
        (RelayState.BACKOFF, RelayEvent.CRASHED_WITH_BUDGET),
        (RelayState.BACKOFF, RelayEvent.CRASHED_NO_BUDGET),
        (RelayState.BACKOFF, RelayEvent.CLIENT_OPENED),
        (RelayState.FAILED, RelayEvent.SPAWNED),
        (RelayState.FAILED, RelayEvent.CRASHED_WITH_BUDGET),
        (RelayState.FAILED, RelayEvent.CRASHED_NO_BUDGET),
        (RelayState.FAILED, RelayEvent.BACKOFF_ELAPSED),
        (RelayState.STOPPED, RelayEvent.SPAWNED),
        (RelayState.STOPPED, RelayEvent.CRASHED_WITH_BUDGET),
        (RelayState.STOPPED, RelayEvent.CRASHED_NO_BUDGET),
        (RelayState.STOPPED, RelayEvent.STOP_REQUESTED),
        (RelayState.STOPPED, RelayEvent.BACKOFF_ELAPSED),
        (RelayState.STOPPED, RelayEvent.CLIENT_OPENED),
    ],
    ids=[
        "starting_backoff_elapsed",
        "starting_client_opened",
        "running_spawned",
        "running_backoff_elapsed",
        "running_client_opened",
        "backoff_spawned",
        "backoff_crashed_with_budget",
        "backoff_crashed_no_budget",
        "backoff_client_opened",
        "failed_spawned",
        "failed_crashed_with_budget",
        "failed_crashed_no_budget",
        "failed_backoff_elapsed",
        "stopped_spawned",
        "stopped_crashed_with_budget",
        "stopped_crashed_no_budget",
        "stopped_stop_requested",
        "stopped_backoff_elapsed",
        "stopped_client_opened",
    ],
)
def test_relay_refusal_of_every_other_pair(source, event):
    with pytest.raises(Refusal) as refused:
        relay_machine.transition(source, event)
    assert refused.value.code == RELAY_STATE_ILLEGAL


# spec: RM-WORKSPACE-HOST-R009.4
def test_the_ontology_declares_the_relay_machine_of_the_code():
    states, edges = ontology.declared("RelayMachine")
    assert states == {state.value for state in RelayState}
    assert edges == {
        (source.value, event.value, target.value)
        for (source, event), target in relay_machine.EDGES.items()
    }


# spec: RM-WORKSPACE-HOST-R009.4
def test_the_relay_table_equals_the_specification():
    assert spec_tables.table("relay-process") == {
        (source.value, event.value, target.value)
        for (source, event), target in relay_machine.EDGES.items()
    }
    assert relay_machine.INITIAL is RelayState.STARTING
    assert {s.value for s in relay_machine.TERMINALS} == {"Stopped"}
