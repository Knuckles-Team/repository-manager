"""The caller identity comes from the verified channel call only."""

from __future__ import annotations

import pytest
from glebe_connector.errors import WORKSPACE_FORBIDDEN, WORKSPACE_NOT_FOUND, Refusal
from support import hosts


# spec: RM-WORKSPACE-PROCESSES-R006.4
def test_other_tenant_is_absent_and_other_principal_is_forbidden(channels, trusted):
    with pytest.raises(Refusal) as tenant:
        channels.open_terminal("alice", "tenant-b", trusted.id)
    assert tenant.value.code == WORKSPACE_NOT_FOUND
    with pytest.raises(Refusal) as principal:
        channels.open_terminal("mallory", hosts.TENANT, trusted.id)
    assert principal.value.code == WORKSPACE_FORBIDDEN
    assert channels.terminals.active(trusted.id) == []


# spec: RM-WORKSPACE-PROCESSES-R006.4
def test_an_unknown_workspace_is_absent(channels):
    with pytest.raises(Refusal) as refused:
        channels.open_terminal("alice", hosts.TENANT, "no-such-workspace")
    assert refused.value.code == WORKSPACE_NOT_FOUND


# spec: RM-WORKSPACE-PROCESSES-R006.4
def test_a_channel_open_takes_no_identity_from_a_message(channels, trusted):
    import inspect

    from glebe_connector.processes.terminal import TerminalManager

    parameters = inspect.signature(TerminalManager.handle_frame).parameters
    assert set(parameters) == {"self", "terminal", "payload"}
