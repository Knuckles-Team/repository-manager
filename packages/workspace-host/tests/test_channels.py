"""The channel kinds the host declares: the handshake lists each with its spec."""

from __future__ import annotations

import json

import pytest
from glebe_connector.processes import channels as channel_module
from scion_sdk.channel.session import ChannelRefusal
from support import served

SECRET_FLAG = "_".join(["secret", "bearing"])
EXPECTED_TERMINAL = {
    "kind": "terminal",
    "direction": "both",
    "framing": "binary",
    "max_message_bytes": 65536,
    "resumable": True,
    "replay_bytes": 1048576,
    "idle_timeout_s": 3600,
    SECRET_FLAG: True,
    "required_scope": "workspace:exec",
    "open_params": [
        {
            "name": "workspace_id",
            "type": "string",
            "required": True,
            "max_length": 128,
            "minimum": None,
            "maximum": None,
        },
        {
            "name": "terminal_id",
            "type": "string",
            "required": False,
            "max_length": 128,
            "minimum": None,
            "maximum": None,
        },
        {
            "name": "shell_id",
            "type": "string",
            "required": False,
            "max_length": 64,
            "minimum": None,
            "maximum": None,
        },
        {
            "name": "cols",
            "type": "integer",
            "required": False,
            "max_length": None,
            "minimum": 1,
            "maximum": 1000,
        },
        {
            "name": "rows",
            "type": "integer",
            "required": False,
            "max_length": None,
            "minimum": 1,
            "maximum": 1000,
        },
    ],
}


# spec: RM-WORKSPACE-PROCESSES-R006.1
def test_handshake_lists_registered_kinds_with_their_specs():
    body = json.loads(served.read_resource("connector://resources"))
    assert body["channels"] == [EXPECTED_TERMINAL]
    scopes = {entry["scope"] for entry in body["scopes"]}
    assert EXPECTED_TERMINAL["required_scope"] in scopes


# spec: RM-WORKSPACE-PROCESSES-R006.1
def test_a_kind_that_is_not_declared_is_unknown(channels, trusted):
    from support import hosts

    with pytest.raises(ChannelRefusal) as refused:
        channels.server.open("lsp", "alice", hosts.TENANT)
    assert refused.value.reason == "CHANNEL_KIND_UNKNOWN"


# spec: RM-WORKSPACE-PROCESSES-R006.1
def test_the_open_parameters_are_a_closed_schema(channels, trusted):
    from support import hosts

    for bad in (
        {},
        {"workspace_id": "w", "extra": "x"},
        {"workspace_id": "w", "cols": 0},
        {"workspace_id": 7},
    ):
        with pytest.raises(ChannelRefusal) as refused:
            channels.server.open("terminal", "alice", hosts.TENANT, bad)
        assert refused.value.reason == "CHANNEL_OPEN_PARAMS_INVALID"


# spec: RM-WORKSPACE-PROCESSES-R006.1
def test_every_declared_spec_has_a_handler_in_the_channel_host(channels):
    assert {spec.kind for spec in channel_module.SPECS} == set(
        channels.server._handlers
    )
