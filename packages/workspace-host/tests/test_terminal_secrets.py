"""A terminal receives secret references in its environment and nowhere else."""

from __future__ import annotations

import logging

import pytest
from glebe_connector import audit
from glebe_connector.errors import REFERENCE_UNRESOLVED, TOOL_NOT_ADMITTED, Refusal
from support import hosts, terminals
from support.terminals import DATA

# spec: RM-WORKSPACE-PROCESSES-R001.5
REF_NAME = "TOKEN_X"
UNSET_REF = "env://DEFINITELY_UNSET_FOR_TEST"


def test_terminal_receives_secret_in_env_and_nowhere_else(
    host, api, tmp_path, monkeypatch, caplog
):
    services, manager = host
    value = hosts.canary("canary")
    monkeypatch.setenv("SOURCE_OF_API_KEY", value)
    record = hosts.open_workspace(
        api, secret_refs={"API_KEY": "env://SOURCE_OF_API_KEY"}
    )
    api.trust_set(record.id, "Grant")
    channels = terminals.make_host(services, tmp_path)
    channels.terminals.shells.entries["shell.env"] = terminals.script(
        tmp_path, "env.sh", "stty raw -echo\nprintf '%s' \"$API_KEY\"\nexec cat"
    )
    try:
        with caplog.at_level(logging.DEBUG):
            session, terminal, wire = terminals.open_terminal(
                channels, record, "shell.env"
            )
            assert wire.wait_for(value.encode())  # the shell sees the value
            terminals.send(session, 1, DATA, b"x")
        served = [
            str(terminal.describe()),
            repr(terminal.process.process.args),
            api.get(record.id).model_dump_json(),
            str(manager.calls),
            caplog.text,
            "".join(e.model_dump_json() for e in audit.read(services, hosts.TENANT)),
        ]
        assert all(value not in text for text in served)
        assert value.encode() not in (tmp_path / "state" / "state.db").read_bytes()
    finally:
        terminals.settle(channels, record.id)


# spec: RM-WORKSPACE-PROCESSES-R001.5
def test_an_unresolved_reference_refuses_the_terminal_and_leaves_nothing_running(
    host, api, tmp_path
):
    services, _ = host
    record = hosts.open_workspace(api, secret_refs={REF_NAME: UNSET_REF})
    api.trust_set(record.id, "Grant")
    channels = terminals.make_host(services, tmp_path)
    with pytest.raises(Refusal) as refused:
        channels.open_terminal("alice", hosts.TENANT, record.id)
    assert refused.value.code == REFERENCE_UNRESOLVED
    assert channels.terminals.active(record.id) == []


# spec: RM-WORKSPACE-PROCESSES-R001.5
def test_a_shell_outside_the_catalog_is_not_admitted(channels, trusted):
    with pytest.raises(Refusal) as refused:
        channels.open_terminal(
            "alice", hosts.TENANT, trusted.id, shell_id="shell.unknown"
        )
    assert refused.value.code == TOOL_NOT_ADMITTED
    assert channels.terminals.active(trusted.id) == []


# spec: RM-WORKSPACE-PROCESSES-R001.5
def test_the_terminal_environment_carries_the_terminal_type(
    channels, trusted, tmp_path
):
    channels.terminals.shells.entries["shell.term"] = terminals.script(
        tmp_path,
        "term.sh",
        'stty raw -echo\nprintf \'%s|%s\' "$TERM" "$COLORTERM"\nexec cat',
    )
    _, _, wire = terminals.open_terminal(channels, trusted, "shell.term")
    assert wire.wait_for(b"xterm-256color|truecolor")
