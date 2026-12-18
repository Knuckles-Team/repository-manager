"""The channel kinds the host declares: the handshake lists each with its spec."""

from __future__ import annotations

import json

import pytest
from glebe_connector.processes import channels as channel_module
from scion_sdk.channel.session import ChannelRefusal
from support import served

EXPECTED_TERMINAL = {
    "kind": "terminal",
    "direction": "both",
    "framing": "binary",
    "max_message_bytes": 65536,
    "resumable": True,
    "replay_bytes": 1048576,
    "idle_timeout_s": 3600,
    "secret_bearing": True,
    "required_scope": "workspace:exec",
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
def test_every_declared_spec_has_a_handler_in_the_channel_host(channels):
    assert {spec.kind for spec in channel_module.SPECS} == set(channels.server._handlers)
