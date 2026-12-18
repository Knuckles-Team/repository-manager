"""The task run state machine: one stored state, one edge table, one transition function.

One task run is one stored state; ``Cancel`` carries a cause that is data of the run, not a state.
An event with no edge is the refusal ``WORKSPACE_STATE_ILLEGAL`` and changes nothing.
"""

from __future__ import annotations

from enum import StrEnum

from glebe_connector.errors import WORKSPACE_STATE_ILLEGAL, Refusal


class TaskState(StrEnum):
    """The closed set of task run states."""

    QUEUED = "Queued"
    RUNNING = "Running"
    SUCCEEDED = "Succeeded"
    FAILED = "Failed"
    CANCELLED = "Cancelled"


class TaskEvent(StrEnum):
    """The closed set of task run events."""

    SLOT_GRANTED = "SlotGranted"
    START_FAILED = "StartFailed"
    CANCEL = "Cancel"
    EXIT_ZERO = "ExitZero"
    EXIT_NON_ZERO = "ExitNonZero"
    TIMED_OUT = "TimedOut"


INITIAL = TaskState.QUEUED
TERMINALS = (TaskState.SUCCEEDED, TaskState.FAILED, TaskState.CANCELLED,)

_S, _E = TaskState, TaskEvent
EDGES: dict[tuple[TaskState, TaskEvent], TaskState] = {
    (_S.QUEUED, _E.SLOT_GRANTED): _S.RUNNING,
    (_S.QUEUED, _E.START_FAILED): _S.FAILED,
    (_S.QUEUED, _E.CANCEL): _S.CANCELLED,
    (_S.RUNNING, _E.EXIT_ZERO): _S.SUCCEEDED,
    (_S.RUNNING, _E.EXIT_NON_ZERO): _S.FAILED,
    (_S.RUNNING, _E.TIMED_OUT): _S.FAILED,
    (_S.RUNNING, _E.CANCEL): _S.CANCELLED,
}


def transition(state: TaskState, event: TaskEvent) -> TaskState:
    """The next state of ``state`` under ``event``; any other pair refuses."""
    try:
        return EDGES[(TaskState(state), TaskEvent(event))]
    except KeyError:
        raise Refusal(
            WORKSPACE_STATE_ILLEGAL, f"a {state} task run does not accept {event}"
        ) from None
