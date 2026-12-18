"""One launcher starts every process: trust first, only ``spawn`` forks, audit at start and exit."""

from __future__ import annotations

import ast
from pathlib import Path

import glebe_connector
import pytest
from glebe_connector import audit, spawn
from glebe_connector.errors import WORKSPACE_TRUST_REQUIRED, Refusal
from support import hosts, imports, scans, terminals

PACKAGE = Path(glebe_connector.__file__).parent


# spec: RM-WORKSPACE-PROCESSES-R006.3
def test_every_start_checks_trust_first_and_only_spawn_forks(
    host, api, workspace, tmp_path
):
    services, _ = host
    channels = terminals.make_host(services, tmp_path)
    with pytest.raises(Refusal) as refused:
        channels.open_terminal("alice", hosts.TENANT, workspace.id)  # Untrusted
    assert refused.value.code == WORKSPACE_TRUST_REQUIRED
    assert spawn.running(workspace.id) == []
    assert channels.terminals.active(workspace.id) == []
    events = audit.read(services, hosts.TENANT)
    assert [(e.kind, e.outcome) for e in events] == [("terminal.open", "refused")]
    starts = [
        where
        for name, node in scans.nodes(PACKAGE, skip="spawn.py")
        if (where := scans.process_start(node))
    ]
    assert starts == []


# spec: RM-WORKSPACE-PROCESSES-R006.3
def test_the_launcher_imports_no_process_api():
    banned = {"subprocess", "pty", "multiprocessing"}
    for module in ("launcher.py", "terminal.py", "channels.py"):
        names = imports.import_names(
            ast.parse((PACKAGE / "processes" / module).read_text())
        )
        assert scans.banned_import(names, banned) is None, module


# spec: RM-WORKSPACE-PROCESSES-R006.3
def test_a_terminal_leaves_an_audit_event_at_start_and_at_exit_without_content(
    channels, trusted, host
):
    services, _ = host
    _, _, wire = terminals.open_terminal(channels, trusted, "shell.exit3")
    assert wire.wait_exit() == (0, 3)
    for _ in range(100):
        events = audit.read(services, hosts.TENANT)
        if len(events) >= 2:
            break
        import time

        time.sleep(0.05)
    assert [(e.kind, e.outcome, e.exit_code) for e in events] == [
        ("terminal.open", "ok", None),
        ("terminal.close", "failed", 3),
    ]
    assert {e.principal for e in events} == {"alice"} and {
        e.workspace_id for e in events
    } == {trusted.id}
    assert set(audit.AuditEvent.model_fields) == {
        "id",
        "seq",
        "ts",
        "kind",
        "workspace_id",
        "tenant",
        "principal",
        "outcome",
        "exit_code",
    }
    log = services.settings.state_dir / "audit" / f"{hosts.TENANT}.jsonl"
    assert oct(log.stat().st_mode & 0o777) == "0o600"
