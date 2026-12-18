"""The terminal kind is registered with the channel runtime and reachable only through it."""

from __future__ import annotations

import json
from pathlib import Path

import glebe_connector
from glebe_connector import lifecycle
from glebe_connector.processes.channels import ChannelHost
from support import hosts, imports, served, terminals
from support.terminals import Wire

PACKAGE = Path(glebe_connector.__file__).parent


# spec: RM-WORKSPACE-PROCESSES-R001.7
def test_terminal_kind_registered_and_listed_in_handshake(channels, trusted):
    body = json.loads(served.read_resource("connector://resources"))
    assert [c["kind"] for c in body["channels"]] == ["terminal"]
    session, terminal = channels.open_terminal("alice", hosts.TENANT, trusted.id)
    assert Wire(session) is not None
    assert channels.handler.bound[session.session_id] is terminal
    assert terminal in channels.terminals.active(trusted.id)


# spec: RM-WORKSPACE-PROCESSES-R001.7
def test_no_code_path_reaches_the_terminal_manager_except_the_channel_registration():
    assert imports.importers(PACKAGE, "glebe_connector.processes.terminal") <= {
        "channels.py",
        "terminal.py",
    }
    assert imports.importers(PACKAGE, "glebe_connector.processes.channels") <= {
        "__init__.py"
    }


# spec: RM-WORKSPACE-PROCESSES-R001.7
def test_the_host_registers_the_workspace_stop_hook_that_ends_terminals(
    host, tmp_path, trusted, api
):
    services, _ = host
    channel_host = ChannelHost(services, shells=terminals.catalog(tmp_path))
    assert channel_host.terminals.on_workspace_stopped in lifecycle._stop_hooks
    _, terminal = channel_host.open_terminal("alice", hosts.TENANT, trusted.id)
    api.close(trusted.id)
    assert terminal.process is not None and not terminal.process.alive()
