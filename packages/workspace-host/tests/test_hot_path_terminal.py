"""Hot-path proof: a real shell session driven through the SDK channel runtime."""

from __future__ import annotations

import pytest
from glebe_connector.errors import TERMINAL_FRAME_INVALID, TERMINAL_LIMIT, Refusal
from glebe_connector.processes.machines import TerminalState
from support import hosts, terminals
from support.terminals import DATA, RESIZE


# spec: RM-WORKSPACE-PROCESSES-R001.8
def test_a_terminal_session_runs_from_open_to_kill_on_close(api, channels, trusted):
    session, terminal, wire = terminals.open_terminal(channels, trusted)
    terminals.send(session, 1, DATA, b"echoed\n")
    assert wire.wait_for(b"echoed\n")
    terminals.send(session, 2, RESIZE, terminals.resize_frame(90, 20))
    assert (terminal.cols, terminal.rows) == (90, 20)
    with pytest.raises(Refusal) as invalid:
        session.receive(3, bytes([42]))
    assert invalid.value.code == TERMINAL_FRAME_INVALID
    channels.connection_lost(session)
    second, wire2 = terminals.attach(channels, trusted, terminal)
    assert wire2.wait_for(b"echoed\n")
    terminals.send(second, 1, DATA, b"again\n")
    assert wire2.wait_for(b"again\n")
    others = [
        terminals.open_terminal(channels, trusted, "shell.default") for _ in range(7)
    ]
    with pytest.raises(Refusal) as limit:
        channels.open_terminal("alice", hosts.TENANT, trusted.id)
    assert limit.value.code == TERMINAL_LIMIT
    api.close(trusted.id)
    assert terminal.state is TerminalState.KILLED
    assert all(t.state is TerminalState.KILLED for _, t, _ in others)
