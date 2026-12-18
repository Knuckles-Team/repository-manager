"""Environment resolution: dev container, toolchain manifests, the host."""

from __future__ import annotations

import json

from glebe_connector import environment
from glebe_connector.errors import ENVIRONMENT_UNRESOLVED
from glebe_connector.models import Environment, EnvironmentStatus
from support import hosts


# spec: RM-WORKSPACE-HOST-R001.3
def a_container_file_resolves_through_the_cli(tmp_path, host, api, workspace, root):
    services, _ = host
    log = hosts.fake_devcontainer(tmp_path)
    (root / ".devcontainer").mkdir()
    (root / ".devcontainer" / "devcontainer.json").write_text("{}")
    (root / ".python-version").write_text("3.12\n")  # ignored: the container file wins
    assert api.get(workspace.id).environment.status == EnvironmentStatus.PENDING_TRUST
    api.trust_set(workspace.id, "Grant")
    assert log.read_text().split() == ["read-configuration", "up"]
    record = api.get(workspace.id)
    assert record.environment == Environment(
        source="container",
        status=EnvironmentStatus.RESOLVED,
        versions={"image": "base:1"},
    )
    assert "FROM_CONTAINER" not in record.model_dump_json()
    resolved = environment.resolve(
        services, services.workspaces.get(workspace.id, hosts.TENANT)
    )
    assert resolved.variables == {"FROM_CONTAINER": "yes"}
    assert resolved.customizations == {"editor": {"x": 1}}
    stored = services.workspaces.get(workspace.id, hosts.TENANT)
    assert "FROM_CONTAINER" not in stored.model_dump_json()
    assert environment.variables(services, stored) == {"FROM_CONTAINER": "yes"}


# spec: RM-WORKSPACE-HOST-R001.3
def manifests_resolve_without_a_container_file(api, workspace, root):
    (root / "rust-toolchain.toml").write_text('[toolchain]\nchannel = "1.88.0"\n')
    (root / ".python-version").write_text("3.14\n")
    (root / ".node-version").write_text("24.1.0\n")
    (root / "lean-toolchain").write_text("leanprover/lean4:v4.20.0\n")
    api.trust_set(workspace.id, "Grant")
    environment_record = api.get(workspace.id).environment
    assert (
        environment_record.source == "manifest"
        and environment_record.status == EnvironmentStatus.RESOLVED
    )
    assert environment_record.versions == {
        "rust": "1.88.0",
        "python": "3.14",
        "node": "24.1.0",
        "lean": "leanprover/lean4:v4.20.0",
    }


# spec: RM-WORKSPACE-HOST-R001.3
def nothing_declared_resolves_to_the_host(api, workspace):
    api.trust_set(workspace.id, "Grant")
    assert api.get(workspace.id).environment == Environment(
        source="host", status=EnvironmentStatus.RESOLVED, versions={}
    )


# spec: RM-WORKSPACE-HOST-R001.3
def a_broken_container_file_refuses_unresolved(tmp_path, host, api, workspace, root):
    services, _ = host
    hosts.fake_devcontainer(tmp_path)
    (root / ".devcontainer").mkdir()
    (root / ".devcontainer" / "devcontainer.json").write_text("BROKEN")
    (root / ".python-version").write_text(
        "3.12\n"
    )  # a manifest must not be the fallback
    api.trust_set(workspace.id, "Grant")
    record = api.get(workspace.id)
    assert (
        record.environment.status == EnvironmentStatus.UNRESOLVED
        and record.environment.source == "container"
    )
    assert record.environment.versions == {}
    code = hosts.refusal_code(
        lambda: environment.resolve(
            services, services.workspaces.get(workspace.id, hosts.TENANT)
        )
    )
    assert code == ENVIRONMENT_UNRESOLVED


# spec: RM-WORKSPACE-HOST-R001.3
def a_missing_tool_refuses_unresolved(host, api, workspace, root):
    services, _ = host
    (root / ".devcontainer.json").write_text("{}")
    api.trust_set(workspace.id, "Grant")
    assert api.get(workspace.id).environment.status == EnvironmentStatus.UNRESOLVED
    stored = services.workspaces.get(workspace.id, hosts.TENANT)
    assert (
        hosts.refusal_code(lambda: environment.resolve(services, stored))
        == ENVIRONMENT_UNRESOLVED
    )
    assert json.loads(stored.model_dump_json())["environment"]["status"] == "unresolved"
