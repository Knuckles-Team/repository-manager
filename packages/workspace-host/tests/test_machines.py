"""The terminal machine: one test per edge, one per refused pair, and the ontology."""

from __future__ import annotations

import pytest
from glebe_connector.errors import WORKSPACE_STATE_ILLEGAL, Refusal
from glebe_connector.processes import machines
from glebe_connector.processes.machines import TerminalEvent, TerminalState
from support import ontology


# spec: RM-WORKSPACE-PROCESSES-R001.1
@pytest.mark.parametrize(
    ("source", "event", "target"),
    [
        (TerminalState.STARTING, TerminalEvent.STARTED, TerminalState.RUNNING),
        (TerminalState.STARTING, TerminalEvent.SPAWN_FAILED, TerminalState.EXITED),
        (TerminalState.STARTING, TerminalEvent.KILL, TerminalState.KILLED),
        (TerminalState.RUNNING, TerminalEvent.CLIENT_DETACHED, TerminalState.DETACHED),
        (TerminalState.RUNNING, TerminalEvent.PROCESS_EXITED, TerminalState.EXITED),
        (TerminalState.RUNNING, TerminalEvent.KILL, TerminalState.KILLED),
        (TerminalState.DETACHED, TerminalEvent.CLIENT_ATTACHED, TerminalState.RUNNING),
        (TerminalState.DETACHED, TerminalEvent.PROCESS_EXITED, TerminalState.EXITED),
        (TerminalState.DETACHED, TerminalEvent.KILL, TerminalState.KILLED),
        (TerminalState.DETACHED, TerminalEvent.DETACH_TIMEOUT, TerminalState.KILLED),
    ],
    ids=[
        "starting_started",
        "starting_spawn_failed",
        "starting_kill",
        "running_client_detached",
        "running_process_exited",
        "running_kill",
        "detached_client_attached",
        "detached_process_exited",
        "detached_kill",
        "detached_detach_timeout",
    ],
)
def test_terminal_edge(source, event, target):
    assert machines.transition(source, event) is target


# spec: RM-WORKSPACE-PROCESSES-R001.1
@pytest.mark.parametrize(
    ("source", "event"),
    [
        (TerminalState.STARTING, TerminalEvent.CLIENT_DETACHED),
        (TerminalState.STARTING, TerminalEvent.CLIENT_ATTACHED),
        (TerminalState.STARTING, TerminalEvent.PROCESS_EXITED),
        (TerminalState.STARTING, TerminalEvent.DETACH_TIMEOUT),
        (TerminalState.RUNNING, TerminalEvent.STARTED),
        (TerminalState.RUNNING, TerminalEvent.SPAWN_FAILED),
        (TerminalState.RUNNING, TerminalEvent.CLIENT_ATTACHED),
        (TerminalState.RUNNING, TerminalEvent.DETACH_TIMEOUT),
        (TerminalState.DETACHED, TerminalEvent.STARTED),
        (TerminalState.DETACHED, TerminalEvent.SPAWN_FAILED),
        (TerminalState.DETACHED, TerminalEvent.CLIENT_DETACHED),
        (TerminalState.EXITED, TerminalEvent.STARTED),
        (TerminalState.EXITED, TerminalEvent.SPAWN_FAILED),
        (TerminalState.EXITED, TerminalEvent.CLIENT_DETACHED),
        (TerminalState.EXITED, TerminalEvent.CLIENT_ATTACHED),
        (TerminalState.EXITED, TerminalEvent.PROCESS_EXITED),
        (TerminalState.EXITED, TerminalEvent.KILL),
        (TerminalState.EXITED, TerminalEvent.DETACH_TIMEOUT),
        (TerminalState.KILLED, TerminalEvent.STARTED),
        (TerminalState.KILLED, TerminalEvent.SPAWN_FAILED),
        (TerminalState.KILLED, TerminalEvent.CLIENT_DETACHED),
        (TerminalState.KILLED, TerminalEvent.CLIENT_ATTACHED),
        (TerminalState.KILLED, TerminalEvent.PROCESS_EXITED),
        (TerminalState.KILLED, TerminalEvent.KILL),
        (TerminalState.KILLED, TerminalEvent.DETACH_TIMEOUT),
    ],
    ids=[
        "starting_client_detached",
        "starting_client_attached",
        "starting_process_exited",
        "starting_detach_timeout",
        "running_started",
        "running_spawn_failed",
        "running_client_attached",
        "running_detach_timeout",
        "detached_started",
        "detached_spawn_failed",
        "detached_client_detached",
        "exited_started",
        "exited_spawn_failed",
        "exited_client_detached",
        "exited_client_attached",
        "exited_process_exited",
        "exited_kill",
        "exited_detach_timeout",
        "killed_started",
        "killed_spawn_failed",
        "killed_client_detached",
        "killed_client_attached",
        "killed_process_exited",
        "killed_kill",
        "killed_detach_timeout",
    ],
)
def test_terminal_refusal_of_every_other_pair(source, event):
    with pytest.raises(Refusal) as refused:
        machines.transition(source, event)
    assert refused.value.code == WORKSPACE_STATE_ILLEGAL


# spec: RM-WORKSPACE-PROCESSES-R001.1
def test_the_table_has_ten_edges_and_the_two_final_states_take_no_event():
    assert len(machines.EDGES) == 10
    assert machines.INITIAL is TerminalState.STARTING
    assert set(machines.TERMINALS) == {TerminalState.EXITED, TerminalState.KILLED}
    assert not [pair for pair in machines.EDGES if pair[0] in machines.TERMINALS]


# spec: RM-WORKSPACE-PROCESSES-R001.1
def test_the_ontology_declares_the_terminal_machine_of_the_code():
    states, edges = ontology.declared("TerminalMachine")
    assert states == {state.value for state in TerminalState}
    assert edges == {
        (source.value, event.value, target.value)
        for (source, event), target in machines.EDGES.items()
    }
