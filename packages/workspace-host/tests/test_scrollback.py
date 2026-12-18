"""Reattach with bounded scrollback: no gap and no repeat."""

from __future__ import annotations

import os
import struct
import time

import pytest
from glebe_connector.errors import (
    CHANNEL_LIMIT,
    CHANNEL_RESUME_EXPIRED,
    WORKSPACE_FORBIDDEN,
    Refusal,
)
from glebe_connector.processes.machines import TerminalState
from glebe_connector.processes.scrollback import Scrollback
from support import hosts, terminals
from support.terminals import DATA, REPLAY_BEGIN, REPLAY_END, Wire


# spec: RM-WORKSPACE-PROCESSES-R001.3
def test_reattach_replays_tail_without_gap_or_repeat(channels, trusted):
    session, terminal, wire = terminals.open_terminal(channels, trusted)
    terminals.send(session, 1, DATA, b"first\n")
    assert wire.wait_for(b"first\n")
    channels.connection_lost(session)
    assert terminal.state is TerminalState.DETACHED
    os.write(
        terminal.process.master_fd, b"while-away\n"
    )  # output with no client attached
    for _ in range(300):
        if terminal.scrollback.total >= len(b"first\nwhile-away\n"):
            break
        time.sleep(0.02)
    second, wire2 = terminals.attach(channels, trusted, terminal)
    assert terminal.state is TerminalState.RUNNING
    assert wire2.wait_for(b"while-away\n")
    payloads = wire2.payloads()
    assert (
        payloads[0][0] == REPLAY_BEGIN and struct.unpack(">Q", payloads[0][1:])[0] == 0
    )
    assert REPLAY_END in [p[0] for p in payloads]
    terminals.send(second, 1, DATA, b"live\n")
    assert wire2.wait_for(b"live\n")
    assert wire2.output() == b"first\nwhile-away\nlive\n"  # no gap, no repeat


# spec: RM-WORKSPACE-PROCESSES-R001.3
def test_a_second_attach_while_running_is_refused(channels, trusted):
    _, terminal, _ = terminals.open_terminal(channels, trusted)
    with pytest.raises(Refusal) as refused:
        channels.open_terminal(
            "alice", hosts.TENANT, trusted.id, terminal_id=terminal.terminal_id
        )
    assert refused.value.code == CHANNEL_LIMIT
    assert terminal.state is TerminalState.RUNNING


# spec: RM-WORKSPACE-PROCESSES-R001.3
def test_another_principal_cannot_attach_and_an_unknown_terminal_is_expired(
    channels, trusted
):
    session, terminal, _ = terminals.open_terminal(channels, trusted)
    channels.connection_lost(session)
    with pytest.raises(Refusal) as other:
        channels.open_terminal(
            "mallory", hosts.TENANT, trusted.id, terminal_id=terminal.terminal_id
        )
    assert other.value.code == WORKSPACE_FORBIDDEN
    with pytest.raises(Refusal) as unknown:
        channels.open_terminal("alice", hosts.TENANT, trusted.id, terminal_id="nope")
    assert unknown.value.code == CHANNEL_RESUME_EXPIRED


# spec: RM-WORKSPACE-PROCESSES-R001.3
def test_the_ring_keeps_the_last_bytes_and_names_the_dropped_count():
    ring = Scrollback(limit=100)
    ring.append(b"a" * 70)
    ring.append(b"b" * 70)
    snapshot = ring.snapshot_and_subscribe()
    assert snapshot.data == b"a" * 30 + b"b" * 70
    assert (snapshot.dropped, snapshot.offset) == (40, 140)
    ring.append(b"c" * 5)
    chunk, after = ring.read_from(snapshot.offset, 1000)
    assert (chunk, after) == (b"c" * 5, 145)
    stale, resumed = ring.read_from(0, 1000)  # an offset the ring no longer holds
    assert resumed == 145 and stale == b"a" * 25 + b"b" * 70 + b"c" * 5


# spec: RM-WORKSPACE-PROCESSES-R001.3
def test_a_terminal_that_exited_replays_its_output_and_exit_frame_within_the_retention(
    channels, trusted
):
    session, terminal = channels.open_terminal(
        "alice", hosts.TENANT, trusted.id, shell_id="shell.exit3"
    )
    wire = Wire(session)
    assert wire.wait_exit() == (0, 3)
    channels.connection_lost(session)
    assert terminal.state is TerminalState.EXITED
    again, wire2 = terminals.attach(channels, trusted, terminal)
    assert wire2.wait_exit() == (0, 3)
    assert terminal.state is TerminalState.EXITED  # the read is no event


# spec: RM-WORKSPACE-PROCESSES-R001.3
def test_a_terminal_retained_past_the_limit_is_expired(host, tmp_path, trusted):
    services, _ = host
    clock = [1000.0]
    channels = terminals.make_host(services, tmp_path, clock=lambda: clock[0])
    channels.terminals._clock = lambda: clock[0]
    session, terminal = channels.open_terminal(
        "alice", hosts.TENANT, trusted.id, shell_id="shell.exit3"
    )
    assert Wire(session).wait_exit() == (0, 3)
    channels.connection_lost(session)
    clock[0] += services.settings.terminal_retain_s + 1
    with pytest.raises(Refusal) as refused:
        channels.open_terminal(
            "alice", hosts.TENANT, trusted.id, terminal_id=terminal.terminal_id
        )
    assert refused.value.code == CHANNEL_RESUME_EXPIRED
    channels.tick()
    assert channels.terminals.get(terminal.terminal_id) is None
