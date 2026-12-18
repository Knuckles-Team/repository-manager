"""The relay process state machine: one stored state, one edge table, one transition function.

One relayed process (a language server or a debug adapter) is one stored state; the restart budget is data of the channel kind.
An event with no edge is the refusal ``WORKSPACE_STATE_ILLEGAL`` and changes nothing.
"""

from __future__ import annotations

from enum import StrEnum

from glebe_connector.errors import WORKSPACE_STATE_ILLEGAL, Refusal


class RelayState(StrEnum):
    """The closed set of relay process states."""

    STARTING = "Starting"
    RUNNING = "Running"
    BACKOFF = "Backoff"
    FAILED = "Failed"
    STOPPED = "Stopped"


class RelayEvent(StrEnum):
    """The closed set of relay process events."""

    SPAWNED = "Spawned"
    CRASHED_WITH_BUDGET = "CrashedWithBudget"
    CRASHED_NO_BUDGET = "CrashedNoBudget"
    STOP_REQUESTED = "StopRequested"
    BACKOFF_ELAPSED = "BackoffElapsed"
    CLIENT_OPENED = "ClientOpened"


INITIAL = RelayState.STARTING
TERMINALS = (RelayState.STOPPED,)

_S, _E = RelayState, RelayEvent
EDGES: dict[tuple[RelayState, RelayEvent], RelayState] = {
    (_S.STARTING, _E.SPAWNED): _S.RUNNING,
    (_S.STARTING, _E.CRASHED_WITH_BUDGET): _S.BACKOFF,
    (_S.STARTING, _E.CRASHED_NO_BUDGET): _S.FAILED,
    (_S.STARTING, _E.STOP_REQUESTED): _S.STOPPED,
    (_S.RUNNING, _E.CRASHED_WITH_BUDGET): _S.BACKOFF,
    (_S.RUNNING, _E.CRASHED_NO_BUDGET): _S.FAILED,
    (_S.RUNNING, _E.STOP_REQUESTED): _S.STOPPED,
    (_S.BACKOFF, _E.BACKOFF_ELAPSED): _S.STARTING,
    (_S.BACKOFF, _E.STOP_REQUESTED): _S.STOPPED,
    (_S.FAILED, _E.CLIENT_OPENED): _S.STARTING,
    (_S.FAILED, _E.STOP_REQUESTED): _S.STOPPED,
}


def transition(state: RelayState, event: RelayEvent) -> RelayState:
    """The next state of ``state`` under ``event``; any other pair refuses."""
    try:
        return EDGES[(RelayState(state), RelayEvent(event))]
    except KeyError:
        raise Refusal(
            WORKSPACE_STATE_ILLEGAL, f"a {state} relay process does not accept {event}"
        ) from None
