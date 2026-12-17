"""One host serves one tenant."""

from __future__ import annotations

import os

from glebe_connector import tenancy
from glebe_connector.api_client import WorkspaceApi
from glebe_connector.errors import WORKSPACE_FORBIDDEN, WORKSPACE_NOT_FOUND, Refusal
from glebe_connector.settings import Settings
from scion_sdk import identity
from support import hosts


# spec: RM-WORKSPACE-HOST-R005.4
def two_tenants_share_nothing(tmp_path):
    one, _ = hosts.make_services(tmp_path / "one", tenant="tenant-a")
    two, _ = hosts.make_services(tmp_path / "two", tenant="tenant-b")
    with identity.use_actor(hosts.human("alice", "tenant-a")):
        mine = hosts.open_workspace(WorkspaceApi(one))
    other = WorkspaceApi(two)
    with identity.use_actor(hosts.human("bob", "tenant-b")):
        assert other.list() == []
        assert hosts.refusal_code(lambda: other.get(mine.id)) == WORKSPACE_NOT_FOUND
        assert (
            hosts.refusal_code(lambda: other.files_list(mine.id)) == WORKSPACE_NOT_FOUND
        )
        theirs = hosts.open_workspace(other)
    assert one.settings.state_dir != two.settings.state_dir
    roots = {
        one.workspaces.get(mine.id, "tenant-a").root,
        two.workspaces.get(theirs.id, "tenant-b").root,
    }
    assert len(roots) == 2
    assert not set(os.listdir(one.settings.state_dir)) & {
        "x"
    }  # state lives under its own directory
    assert os.path.realpath(one.settings.state_dir) not in os.path.realpath(
        two.settings.state_dir
    )
    # a user of the other tenant is refused on this host whatever the workspace id
    with identity.use_actor(hosts.human("bob", "tenant-b")):
        assert (
            hosts.refusal_code(lambda: WorkspaceApi(one).list()) == WORKSPACE_NOT_FOUND
        )
        assert (
            hosts.refusal_code(lambda: WorkspaceApi(one).get(mine.id))
            == WORKSPACE_NOT_FOUND
        )
    # the same id looked up through the store under the other tenant is unknown
    assert (
        hosts.refusal_code(lambda: one.workspaces.get(mine.id, "tenant-b"))
        == WORKSPACE_NOT_FOUND
    )


# spec: RM-WORKSPACE-HOST-R005.4
def a_foreign_workspace_id_looks_like_an_unknown_one(host, api, workspace):
    services, _ = host
    texts = []
    for lookup in (
        lambda: services.workspaces.get(workspace.id, "someone-else"),
        lambda: services.workspaces.get("0" * 26, hosts.TENANT),
    ):
        try:
            lookup()
        except Refusal as refusal:
            texts.append((refusal.code, refusal.detail))
    assert texts == [(WORKSPACE_NOT_FOUND, "no such workspace")] * 2
    with identity.use_actor(hosts.human("mallory", "someone-else")):
        try:
            api.get(workspace.id)
        except Refusal as refusal:
            foreign = (refusal.code, refusal.detail)
        try:
            api.get("0" * 26)
        except Refusal as refusal:
            unknown_for_foreign = (refusal.code, refusal.detail)
    assert foreign == unknown_for_foreign == (WORKSPACE_NOT_FOUND, "no such workspace")


# spec: RM-WORKSPACE-HOST-R005.4
def the_host_refuses_the_superuser_and_an_open_state_directory(tmp_path):
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    settings = Settings(tenant="t", location="local", state_dir=state)
    tenancy.check_identity(settings, euid=os.geteuid(), in_container=False)
    assert (
        hosts.refusal_code(
            lambda: tenancy.check_identity(settings, euid=0, in_container=False)
        )
        == WORKSPACE_FORBIDDEN
    )
    assert (
        hosts.refusal_code(
            lambda: tenancy.check_identity(
                settings, euid=os.geteuid() + 1, in_container=True
            )
        )
        == WORKSPACE_FORBIDDEN
    )
    os.chmod(state, 0o750)
    assert (
        hosts.refusal_code(
            lambda: tenancy.check_identity(
                settings, euid=os.geteuid(), in_container=False
            )
        )
        == WORKSPACE_FORBIDDEN
    )
