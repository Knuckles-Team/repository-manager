"""The workspace machine: one edge table, one transition function."""

from __future__ import annotations

import itertools
import sys

from glebe_connector import lifecycle, spawn
from glebe_connector.errors import WORKSPACE_STATE_ILLEGAL, Refusal
from glebe_connector.models import Event, State, TrustEvent
from support import hosts

# The edge table of data-model.md, written out independently of the code under test.
EDGES = {
    ("Absent", "Open"): "Provisioning",
    ("Provisioning", "Provisioned"): "Ready",
    ("Provisioning", "ProvisionFailed"): "Failed",
    ("Provisioning", "Stop"): "Stopped",
    ("Ready", "Suspend"): "Suspended",
    ("Suspended", "Resume"): "Ready",
    ("Suspended", "ResumeFailed"): "Failed",
    ("Ready", "Fail"): "Failed",
    ("Failed", "Retry"): "Provisioning",
    ("Ready", "Stop"): "Stopped",
    ("Suspended", "Stop"): "Stopped",
    ("Failed", "Stop"): "Stopped",
}


# spec: RM-WORKSPACE-HOST-R001.1
def every_edge_applies_and_every_other_pair_refuses():
    pairs = list(itertools.product(State, Event))
    assert len(pairs) == 54
    applied = refused = 0
    for state, event in pairs:
        expected = EDGES.get((state.value, event.value))
        if expected is None:
            try:
                lifecycle.transition(state, event)
            except Refusal as refusal:
                assert refusal.code == WORKSPACE_STATE_ILLEGAL
                refused += 1
            else:
                raise AssertionError(f"{state} + {event} must refuse")
        else:
            assert lifecycle.transition(state, event).value == expected
            applied += 1
    assert (applied, refused) == (12, 42)


# spec: RM-WORKSPACE-HOST-R001.1
def state_survives_a_restart(tmp_path, host, api, workspace):
    services, manager = host
    assert workspace.state is State.READY
    reborn, _ = hosts.make_services(tmp_path, manager=manager)
    record = reborn.workspaces.get(workspace.id, hosts.TENANT)
    assert record.state is State.READY
    assert record.rev == services.workspaces.get(workspace.id, hosts.TENANT).rev
    assert not hasattr(workspace, "root")
    assert "root" not in workspace.model_dump()
    assert "fence_token" not in workspace.model_dump_json()


# spec: RM-WORKSPACE-HOST-R001.1
def a_refused_event_leaves_the_record_unchanged(host, api, workspace):
    services, _ = host
    before = services.workspaces.get(workspace.id, hosts.TENANT)
    try:
        lifecycle.apply_event(services.workspaces, before, Event.OPEN)
    except Refusal as refusal:
        assert refusal.code == WORKSPACE_STATE_ILLEGAL
    else:
        raise AssertionError("Ready + Open must refuse")
    assert services.workspaces.get(workspace.id, hosts.TENANT) == before


# spec: RM-WORKSPACE-HOST-R001.1
def stop_runs_the_registered_hooks(host, api, workspace):
    services, _ = host
    api.trust_set(workspace.id, TrustEvent.GRANT.value)
    record = services.workspaces.get(workspace.id, hosts.TENANT)
    child = spawn.spawn(
        services,
        record,
        spawn.StartSpec(
            kind="test", argv=(sys.executable, "-c", "import time; time.sleep(60)")
        ),
    )
    order: list[str] = []
    seen_alive: list[bool] = []

    def first(workspace_id: str) -> None:
        order.append(f"first:{workspace_id}")
        seen_alive.append(child.alive())

    def second(workspace_id: str) -> None:
        order.append(f"second:{workspace_id}")
        seen_alive.append(child.alive())

    lifecycle.register_stop_hook(first)
    lifecycle.register_stop_hook(second)
    stopped = api.close(workspace.id)
    assert stopped.state is State.STOPPED
    assert order == [f"first:{workspace.id}", f"second:{workspace.id}"]
    assert seen_alive == [True, True]  # spawn.kill_all runs last
    assert not child.alive()
    assert "release" in host[1].actions()
