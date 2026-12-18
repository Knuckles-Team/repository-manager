"""Terminal transcripts are secret-bearing: held in memory only and never logged."""

from __future__ import annotations

import ast
import logging
from pathlib import Path

import glebe_connector
from glebe_connector.processes import channels as channel_module
from support import hosts, terminals
from support.terminals import DATA

PROCESSES = Path(glebe_connector.__file__).parent / "processes"


# spec: RM-WORKSPACE-PROCESSES-R001.6
def test_terminal_bytes_stay_in_memory_and_the_channel_is_marked_secret_bearing(
    channels, trusted, host, tmp_path, caplog
):
    services, _ = host
    assert channel_module.TERMINAL_SPEC.secret_bearing is True
    canary = hosts.canary("transcript").encode()
    with caplog.at_level(logging.DEBUG):
        session, terminal, wire = terminals.open_terminal(channels, trusted)
        terminals.send(session, 1, DATA, canary)
        assert wire.wait_for(canary)
        channels.connection_lost(session)
    assert canary not in caplog.text.encode()
    for path in [*services.settings.state_dir.rglob("*"), *tmp_path.rglob("*")]:
        if path.is_file() and path.stat().st_size < 50_000_000:
            assert canary not in path.read_bytes(), path


# spec: RM-WORKSPACE-PROCESSES-R001.6
def test_no_source_writes_scrollback_bytes_to_a_file_or_a_logger():
    for module in PROCESSES.glob("*.py"):
        tree = ast.parse(module.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                owner = ast.unparse(node.func.value)
                if owner in {"_LOG", "logger", "logging"}:
                    assert "scrollback" not in ast.unparse(node), module.name
                    assert "payload" not in ast.unparse(node), module.name
        text = module.read_text()
        if module.name == "scrollback.py":
            assert (
                "open(" not in text
                and "write_bytes" not in text
                and "logging" not in text
            )


# spec: RM-WORKSPACE-PROCESSES-R001.6
def test_the_scrollback_replay_goes_to_the_owner_principal_only(channels, trusted):
    import pytest
    from glebe_connector.errors import WORKSPACE_FORBIDDEN, Refusal

    session, terminal, _ = terminals.open_terminal(channels, trusted)
    channels.connection_lost(session)
    with pytest.raises(Refusal) as refused:
        channels.open_terminal(
            "mallory", hosts.TENANT, trusted.id, terminal_id=terminal.terminal_id
        )
    assert refused.value.code == WORKSPACE_FORBIDDEN
