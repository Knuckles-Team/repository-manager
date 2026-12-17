"""Open leases one checkout through the repository manager and never runs git."""

from __future__ import annotations

import ast
import time
from pathlib import Path

from glebe_connector import checkout
from glebe_connector.errors import (
    WORKSPACE_LOCATION_UNREACHABLE,
    WORKSPACE_STATE_ILLEGAL,
)
from glebe_connector.models import State
from support import hosts

PACKAGE = Path(__file__).resolve().parents[1] / "glebe_connector"


# spec: RM-WORKSPACE-HOST-R001.2
def open_leases_a_checkout_through_the_port(host, api):
    services, manager = host
    record = hosts.open_workspace(
        api, key="key-1", secret_refs={"API_KEY": "env://SOURCE_VAR"}
    )
    assert record.state is State.READY
    assert record.location == "local"
    assert len(record.id) == 26
    allocate = manager.calls[0]
    assert allocate["tool"] == "rm_workspace_checkout"
    assert allocate["action"] == "allocate"
    assert {
        k: allocate[k]
        for k in (
            "tenant",
            "principal",
            "repository",
            "branch",
            "location",
            "idempotency_key",
        )
    } == {
        "tenant": hosts.TENANT,
        "principal": "alice",
        "repository": "repo",
        "branch": "main",
        "location": "local",
        "idempotency_key": "key-1",
    }
    stored = services.workspaces.get(record.id, hosts.TENANT)
    assert stored.root and stored.checkout_id and stored.fence_token
    served = record.model_dump_json()
    assert stored.root not in served and stored.fence_token not in served
    assert "SOURCE_VAR" not in served
    assert [r.model_dump() for r in record.secret_refs] == [
        {"name": "API_KEY", "scheme": "env"}
    ]
    ref = api.checkout_ref(record.id)
    assert (ref.checkout_id, ref.fence_token) == (
        stored.checkout_id,
        stored.fence_token,
    )
    again = hosts.open_workspace(
        api, key="key-1", secret_refs={"API_KEY": "env://SOURCE_VAR"}
    )
    assert again.id == record.id
    assert manager.actions() == ["allocate"]


# spec: RM-WORKSPACE-HOST-R001.2
def a_key_reused_with_other_parameters_is_refused(api):
    hosts.open_workspace(api, key="shared")
    code = hosts.refusal_code(
        lambda: hosts.open_workspace(api, key="shared", repository="other")
    )
    assert code == WORKSPACE_STATE_ILLEGAL


# spec: RM-WORKSPACE-HOST-R001.2
def the_lease_is_kept_alive_and_released_on_close(host, api):
    services, manager = host
    services.leases = checkout.LeaseKeeper(services.port, 0.05)
    record = hosts.open_workspace(api)
    deadline = time.monotonic() + 5
    while "heartbeat" not in manager.actions() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert "heartbeat" in manager.actions()
    stored = services.workspaces.get(record.id, hosts.TENANT)
    api.close(record.id)
    release = manager.calls[-1]
    assert release["action"] == "release"
    assert release["checkout_id"] == stored.checkout_id
    assert release["fence_token"] == stored.fence_token
    assert services.leases.active() == []


# spec: RM-WORKSPACE-HOST-R001.2
def host_never_runs_git_for_worktrees():
    offenders = []
    for module in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(module.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                words = node.value.split()
                if words[:1] == ["git"] or "worktree" in words:
                    offenders.append(f"{module.name}:{node.lineno}")
    assert offenders == []
    checkout_source = (PACKAGE / "checkout.py").read_text()
    assert "rm_workspace_checkout" in checkout_source
    assert "repository_manager" not in checkout_source


# spec: RM-WORKSPACE-HOST-R001.2
def an_unreachable_manager_fails_the_workspace(host, api):
    services, manager = host
    clock = [0.0]
    services.port.breaker.clock = lambda: clock[0]
    manager.failure = ConnectionError("down")
    for number in range(5):
        code = hosts.refusal_code(
            lambda n=number: hosts.open_workspace(api, key=f"k-{n}")
        )
        assert code == WORKSPACE_LOCATION_UNREACHABLE
    assert len(manager.calls) == 5
    states = {w.state for w in services.workspaces.list(hosts.TENANT)}
    assert states == {State.FAILED}
    # the breaker is open: no sixth call reaches the manager
    assert (
        hosts.refusal_code(lambda: hosts.open_workspace(api, key="k-5"))
        == WORKSPACE_LOCATION_UNREACHABLE
    )
    assert len(manager.calls) == 5
    # after the cool-down a retry of a failed open recovers it
    clock[0] = 31.0
    manager.failure = None
    recovered = hosts.open_workspace(api, key="k-0")
    assert recovered.state is State.READY
    assert len(manager.calls) == 6


# spec: RM-WORKSPACE-HOST-R001.2
def a_foreign_location_is_unreachable(api):
    assert hosts.refusal_code(lambda: hosts.open_workspace(api, location="cloud")) == (
        WORKSPACE_LOCATION_UNREACHABLE
    )


# spec: RM-WORKSPACE-HOST-R001.2
def a_fence_token_appears_in_logs_as_eight_hex_characters(caplog, host, api):
    services, _ = host
    with caplog.at_level("DEBUG"):
        record = hosts.open_workspace(api)
    stored = services.workspaces.get(record.id, hosts.TENANT)
    assert stored.fence_token not in caplog.text
    assert checkout.fence_digest(stored.fence_token) in caplog.text
