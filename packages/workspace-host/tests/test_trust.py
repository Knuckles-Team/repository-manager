"""Workspace trust and the one process start."""

from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path

from glebe_connector import spawn, trust
from glebe_connector.errors import (
    REFERENCE_UNRESOLVED,
    WORKSPACE_STATE_ILLEGAL,
    WORKSPACE_TRUST_REQUIRED,
    WORKSPACE_TRUST_STATE_ILLEGAL,
)
from glebe_connector.models import State, Trust, TrustEvent
from support import hosts, scans

PACKAGE = Path(__file__).resolve().parents[1] / "glebe_connector"


# spec: RM-WORKSPACE-HOST-R005.1
def every_edge_applies_and_every_other_pair_refuses():
    edges = {
        (Trust.UNTRUSTED, TrustEvent.GRANT): Trust.TRUSTED,
        (Trust.TRUSTED, TrustEvent.REVOKE): Trust.UNTRUSTED,
        (Trust.TRUSTED, TrustEvent.HOST_CHANGED): Trust.UNTRUSTED,
    }
    refused = 0
    for state in Trust:
        for event in TrustEvent:
            if (state, event) in edges:
                assert trust.trust_transition(state, event) is edges[(state, event)]
            else:
                assert hosts.refusal_code(
                    lambda s=state, e=event: trust.trust_transition(s, e)
                ) == (WORKSPACE_TRUST_STATE_ILLEGAL)
                refused += 1
    assert refused == 3


# spec: RM-WORKSPACE-HOST-R005.1
def missing_state_fails_closed_and_a_changed_host_revokes(
    tmp_path, host, api, workspace
):
    services, manager = host
    assert api.trust_get(workspace.id).state is Trust.UNTRUSTED
    assert api.get(workspace.id).trust is Trust.UNTRUSTED
    granted = api.trust_set(workspace.id, "Grant")
    assert granted.state is Trust.TRUSTED and granted.host_id == services.host_id
    assert api.get(workspace.id).trust is Trust.TRUSTED
    assert (
        hosts.refusal_code(lambda: api.trust_set(workspace.id, "Grant"))
        == WORKSPACE_TRUST_STATE_ILLEGAL
    )
    record = services.workspaces.get(workspace.id, hosts.TENANT)
    trust.require_trusted(services, record)

    # the same state directory on another host identity
    moved, _ = hosts.make_services(tmp_path, manager=manager)
    object.__setattr__(moved, "host_id", "another-host")
    assert (
        hosts.refusal_code(lambda: trust.require_trusted(moved, record))
        == WORKSPACE_TRUST_REQUIRED
    )
    changed = trust.host_changed(moved)
    assert [c.state for c in changed] == [Trust.UNTRUSTED]
    assert moved.trusts.get("alice", "repo", "local").state is Trust.UNTRUSTED
    stored = moved.workspaces.get(workspace.id, hosts.TENANT)
    assert trust.served_trust(moved, stored) is Trust.UNTRUSTED
    assert trust.host_changed(moved) == []


# spec: RM-WORKSPACE-HOST-R005.1
def trust_is_stored_once_and_the_workspace_reads_it_from_the_table(
    host, api, workspace
):
    import json
    import sqlite3

    services, _ = host
    api.trust_set(workspace.id, "Grant")
    assert api.get(workspace.id).trust is Trust.TRUSTED
    assert [w.trust for w in api.list()] == [Trust.TRUSTED]
    with sqlite3.connect(services.workspaces.database.path) as db:
        bodies = [
            json.loads(row[0]) for row in db.execute("select body from workspace")
        ]
    assert bodies and all("trust" not in body for body in bodies)
    api.trust_set(workspace.id, "Revoke")
    assert api.get(workspace.id).trust is Trust.UNTRUSTED


# spec: RM-WORKSPACE-HOST-R005.5
def every_start_checks_trust(tmp_path, host, api, workspace):
    services, _ = host
    marker = tmp_path / "started"
    record = services.workspaces.get(workspace.id, hosts.TENANT)
    argv = (sys.executable, "-c", f"open({str(marker)!r}, 'w').write('x')")
    assert (
        hosts.refusal_code(
            lambda: spawn.spawn(
                services, record, spawn.StartSpec(kind="test", argv=argv)
            )
        )
        == WORKSPACE_TRUST_REQUIRED
    )
    assert not marker.exists() and spawn.running(record.id) == []

    # a trust check comes before any secret is resolved
    services.workspaces.save(
        record.model_copy(
            update={"secret_targets": {"A": "env://UNSET_VARIABLE_FOR_TEST"}}
        )
    )
    record = services.workspaces.get(workspace.id, hosts.TENANT)
    assert (
        hosts.refusal_code(
            lambda: spawn.spawn(
                services, record, spawn.StartSpec(kind="test", argv=argv)
            )
        )
        == WORKSPACE_TRUST_REQUIRED
    )

    api.trust_set(workspace.id, "Grant")
    assert (
        hosts.refusal_code(
            lambda: spawn.spawn(
                services, record, spawn.StartSpec(kind="test", argv=argv)
            )
        )
        == REFERENCE_UNRESOLVED
    )
    services.workspaces.save(
        services.workspaces.get(workspace.id, hosts.TENANT).model_copy(
            update={"secret_targets": {}}
        )
    )
    record = services.workspaces.get(workspace.id, hosts.TENANT)
    done = spawn.run_capture(services, record, spawn.StartSpec(kind="test", argv=argv))
    assert done.returncode == 0 and marker.read_text() == "x"

    # a workspace that is not Ready never starts a process, trusted or not
    api.close(workspace.id)
    stopped = services.workspaces.get(workspace.id, hosts.TENANT)
    assert stopped.state is State.STOPPED
    marker.unlink()
    assert (
        hosts.refusal_code(
            lambda: spawn.spawn(
                services, stopped, spawn.StartSpec(kind="test", argv=argv)
            )
        )
        == WORKSPACE_STATE_ILLEGAL
    )
    assert not marker.exists()


# spec: RM-WORKSPACE-HOST-R005.5
def no_other_module_starts_a_process():
    banned = {"subprocess", "pty"}
    offenders = []
    for name, node in scans.nodes(PACKAGE, skip="spawn.py"):
        hit = scans.banned_import(scans.import_names(node), banned)
        hit = hit or scans.process_start(node)
        if hit:
            offenders.append(f"{scans.where(name, node)} {hit}")
    assert offenders == []
    assert "subprocess.Popen" in (PACKAGE / "spawn.py").read_text()


def a_revoke_ends_running_processes(host, api, workspace):
    services, _ = host
    api.trust_set(workspace.id, "Grant")
    record = services.workspaces.get(workspace.id, hosts.TENANT)
    polite = spawn.spawn(
        services,
        record,
        spawn.StartSpec(
            kind="test", argv=(sys.executable, "-c", "import time; time.sleep(60)")
        ),
    )
    stubborn_code = (
        "import signal, time; signal.signal(signal.SIGHUP, signal.SIG_IGN);"
        " print('ready', flush=True); time.sleep(60)"
    )
    stubborn = spawn.spawn(
        services,
        record,
        spawn.StartSpec(
            kind="test", argv=(sys.executable, "-c", stubborn_code), capture=True
        ),
    )
    assert stubborn.process.stdout is not None
    assert stubborn.process.stdout.readline().strip() == b"ready"
    assert len(spawn.running(record.id)) == 2
    started = time.monotonic()
    api.trust_set(workspace.id, "Revoke")
    elapsed = time.monotonic() - started
    assert elapsed < 6.0
    assert not polite.alive() and not stubborn.alive()
    assert polite.process.returncode == -signal.SIGHUP
    assert stubborn.process.returncode == -signal.SIGKILL
    assert spawn.running(record.id) == []
    assert (
        hosts.refusal_code(
            lambda: spawn.spawn(
                services,
                record,
                spawn.StartSpec(kind="test", argv=(sys.executable, "-c", "pass")),
            )
        )
        == WORKSPACE_TRUST_REQUIRED
    )


# spec: RM-WORKSPACE-HOST-R005.5
def a_started_process_runs_in_its_own_group_with_limits(host, api, workspace):
    services, _ = host
    api.trust_set(workspace.id, "Grant")
    record = services.workspaces.get(workspace.id, hosts.TENANT)
    code = "import os, resource; print(os.getpgrp() == os.getpid(), resource.getrlimit(resource.RLIMIT_NOFILE)[0], os.getcwd())"
    done = spawn.run_capture(
        services,
        record,
        spawn.StartSpec(kind="test", argv=(sys.executable, "-c", code)),
    )
    group, nofile, cwd = done.stdout.decode().split()
    assert group == "True" and nofile == "4096"
    assert os.path.realpath(cwd) == os.path.realpath(record.root)
