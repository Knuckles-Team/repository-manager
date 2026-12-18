"""The terminal state machine: one stored state, one edge table, one transition function.

A terminal starts in ``Starting`` and ends in ``Exited`` or ``Killed``. The state is the
single field ``Terminal.state``; no flag and no nullable timestamp encodes it. An event
with no edge is the refusal ``WORKSPACE_STATE_ILLEGAL`` and changes nothing.
"""

from __future__ import annotations

from enum import StrEnum

from glebe_connector.errors import WORKSPACE_STATE_ILLEGAL, Refusal


class TerminalState(StrEnum):
    """The closed set of terminal states."""

    STARTING = "Starting"
    RUNNING = "Running"
    DETACHED = "Detached"
    EXITED = "Exited"
    KILLED = "Killed"


class TerminalEvent(StrEnum):
    """The closed set of terminal events."""

    STARTED = "Started"
    SPAWN_FAILED = "SpawnFailed"
    CLIENT_DETACHED = "ClientDetached"
    CLIENT_ATTACHED = "ClientAttached"
    PROCESS_EXITED = "ProcessExited"
    KILL = "Kill"
    DETACH_TIMEOUT = "DetachTimeout"


INITIAL = TerminalState.STARTING
TERMINALS = (TerminalState.EXITED, TerminalState.KILLED)

_S, _E = TerminalState, TerminalEvent
EDGES: dict[tuple[TerminalState, TerminalEvent], TerminalState] = {
    (_S.STARTING, _E.STARTED): _S.RUNNING,
    (_S.STARTING, _E.SPAWN_FAILED): _S.EXITED,
    (_S.STARTING, _E.KILL): _S.KILLED,
    (_S.RUNNING, _E.CLIENT_DETACHED): _S.DETACHED,
    (_S.RUNNING, _E.PROCESS_EXITED): _S.EXITED,
    (_S.RUNNING, _E.KILL): _S.KILLED,
    (_S.DETACHED, _E.CLIENT_ATTACHED): _S.RUNNING,
    (_S.DETACHED, _E.PROCESS_EXITED): _S.EXITED,
    (_S.DETACHED, _E.KILL): _S.KILLED,
    (_S.DETACHED, _E.DETACH_TIMEOUT): _S.KILLED,
}


def transition(state: TerminalState, event: TerminalEvent) -> TerminalState:
    """The next state of ``state`` under ``event``; any other pair refuses."""
    try:
        return EDGES[(TerminalState(state), TerminalEvent(event))]
    except KeyError:
        raise Refusal(
            WORKSPACE_STATE_ILLEGAL, f"a {state} terminal does not accept {event}"
        ) from None
