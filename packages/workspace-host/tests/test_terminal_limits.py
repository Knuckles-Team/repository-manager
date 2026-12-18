"""Terminal limits, kill on close, exit status and the detach timeout."""

from __future__ import annotations

import time

import pytest
from glebe_connector import spawn
from glebe_connector.errors import TERMINAL_LIMIT, TERMINAL_STATE_ILLEGAL, Refusal
from glebe_connector.processes.machines import TerminalState
from support import hosts, terminals


# spec: RM-WORKSPACE-PROCESSES-R001.4
def test_ninth_terminal_refused_and_close_kills_all_in_6s(host, api, channels, trusted):
    opened = [
        terminals.open_terminal(channels, trusted, "shell.default") for _ in range(8)
    ]
    with pytest.raises(Refusal) as refused:
        channels.open_terminal("alice", hosts.TENANT, trusted.id)
    assert refused.value.code == TERMINAL_LIMIT
    started = time.monotonic()
    api.close(trusted.id)
    assert time.monotonic() - started < 6.0
    for _, terminal, _ in opened:
        assert terminal.state is TerminalState.KILLED
        assert terminal.exit is not None
        assert not terminal.process.alive()


# spec: RM-WORKSPACE-PROCESSES-R001.4
def test_a_process_that_ignores_the_hang_up_is_killed_after_the_grace(
    channels, trusted, tmp_path
):
    stubborn = terminals.script(
        tmp_path, "stubborn.sh", "trap '' HUP\nwhile :; do sleep 1; done"
    )
    channels.terminals.shells.entries["shell.stubborn"] = stubborn
    _, terminal, _ = terminals.open_terminal(channels, trusted, "shell.stubborn")
    time.sleep(0.3)
    started = time.monotonic()
    assert channels.terminals.kill_all(trusted.id, grace=1.0) == 1
    assert time.monotonic() - started < 3.0
    assert terminal.exit is not None and terminal.exit.signal == "SIGKILL"
    assert terminal.state is TerminalState.KILLED


# spec: RM-WORKSPACE-PROCESSES-R001.4
def test_each_final_terminal_records_a_code_or_a_signal_once(channels, trusted):
    session, code_terminal, wire = terminals.open_terminal(
        channels, trusted, "shell.exit3"
    )
    assert wire.wait_exit() == (0, 3)
    assert (code_terminal.exit.code, code_terminal.exit.signal) == (3, None)
    assert code_terminal.state is TerminalState.EXITED
    _, signalled, wire2 = terminals.open_terminal(channels, trusted, "shell.sig")
    assert wire2.wait_exit() is not None
    assert signalled.exit.signal == "SIGTERM" and signalled.exit.code is None
    assert signalled.record_exit(type(signalled.exit)(code=9)) is False  # once only
    assert signalled.exit.signal == "SIGTERM"


# spec: RM-WORKSPACE-PROCESSES-R001.4
def test_a_caller_kill_ends_the_terminal_and_a_second_kill_refuses(channels, trusted):
    _, terminal, wire = terminals.open_terminal(channels, trusted)
    channels.terminals.kill(terminal)
    assert terminal.state is TerminalState.KILLED
    assert wire.wait_exit() is not None
    with pytest.raises(Refusal) as refused:
        channels.terminals.kill(terminal)
    assert refused.value.code == TERMINAL_STATE_ILLEGAL
    assert terminal.state is TerminalState.KILLED


# spec: RM-WORKSPACE-PROCESSES-R001.4
def test_a_terminal_detached_past_the_ttl_is_killed_by_the_tick(
    host, tmp_path, trusted
):
    services, _ = host
    clock = [5000.0]
    channels = terminals.make_host(services, tmp_path)
    channels.terminals._clock = lambda: clock[0]
    try:
        session, terminal, _ = terminals.open_terminal(channels, trusted)
        channels.connection_lost(session)
        assert terminal.state is TerminalState.DETACHED
        channels.terminals.tick()
        assert terminal.state is TerminalState.DETACHED
        clock[0] += services.settings.terminal_detach_ttl_s + 1
        channels.terminals.tick()
        assert terminal.state is TerminalState.KILLED
        deadline = time.monotonic() + 8
        while terminal.process.alive() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not terminal.process.alive()
    finally:
        terminals.settle(channels, trusted.id)


# spec: RM-WORKSPACE-PROCESSES-R001.4
def test_input_after_the_terminal_ended_is_refused_and_the_process_group_is_gone(
    channels, trusted
):
    session, terminal, wire = terminals.open_terminal(channels, trusted, "shell.exit3")
    assert wire.wait_exit() == (0, 3)
    with pytest.raises(Exception) as refused:
        terminals.send(session, 1, terminals.DATA, b"x")
    assert getattr(refused.value, "reason", getattr(refused.value, "code", "")) in (
        TERMINAL_STATE_ILLEGAL,
        "CHANNEL_STATE_ILLEGAL",
    )
    assert not [p for p in spawn.running(trusted.id) if p.pid == terminal.process.pid]
