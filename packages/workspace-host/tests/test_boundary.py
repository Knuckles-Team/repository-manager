"""The host and the repository manager never import each other; no forge credential reaches a child."""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

from glebe_connector import secrets, spawn
from glebe_connector.errors import WORKSPACE_FORBIDDEN
from glebe_connector.models import TrustEvent
from support import hosts, imports

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = PACKAGE_ROOT.parents[1]

DENIED = [
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "GITLAB_TOKEN",
    "GITEA_TOKEN",
    "PYPI_TOKEN",
    "UV_PUBLISH_TOKEN",
    "TWINE_PASSWORD",
    "NPM_TOKEN",
    "CARGO_REGISTRY_TOKEN",
    "HOMEBREW_GITHUB_API_TOKEN",
    "GITHUB_TOKEN_ENTERPRISE",
    "GH_TOKEN_2",
    "DEPLOY_RELEASE_KEY",
]


# spec: RM-WORKSPACE-HOST-R010.1
def the_host_imports_nothing_from_repository_manager():
    assert (
        imports.offenders(PACKAGE_ROOT / "glebe_connector", "repository_manager") == []
    )


# spec: RM-WORKSPACE-HOST-R010.1
def the_host_declares_no_dependency_on_the_manager_and_one_connector_entry_point():
    project = tomllib.loads((PACKAGE_ROOT / "pyproject.toml").read_text())["project"]
    assert project["name"] == "glebe-connector"
    names = {
        d.split("[")[0].split(">")[0].split("<")[0].split("=")[0].strip().lower()
        for d in project["dependencies"]
    }
    assert "repository-manager" not in names and "repository_manager" not in names
    assert project["entry-points"]["scion_sdk.connector"] == {
        "glebe-connector": "glebe_connector:connector"
    }
    assert project["scripts"] == {"glebe-connector": "glebe_connector.__main__:main"}
    root = tomllib.loads((REPOSITORY / "pyproject.toml").read_text())
    assert root["tool"]["pipelines"]["release-packages"] == [
        "packages/workspace-host",
        ".",
    ]
    root_names = {
        d.split("[")[0].split(">")[0].split("<")[0].split("=")[0].strip()
        for d in root["project"]["dependencies"]
    }
    assert "glebe-connector" not in root_names


# spec: RM-WORKSPACE-HOST-R010.2
def the_spawn_environment_is_an_allowlist_without_forge_or_release_credentials(
    tmp_path, host, api, workspace
):
    services, _ = host
    canaries = {
        name: f"canary-{index}-{name.lower()}" for index, name in enumerate(DENIED)
    }
    unrelated = {
        "OTHER_SECRET": "canary-other",
        "AWS_SECRET_ACCESS_KEY": "canary-aws",
        "LC_ALL": "C.UTF-8",
    }
    services.host_env = {**hosts.host_environment(tmp_path), **canaries, **unrelated}
    api.trust_set(workspace.id, TrustEvent.GRANT.value)
    record = services.workspaces.get(workspace.id, hosts.TENANT)
    code = "import json, os; print(json.dumps(dict(os.environ)))"
    done = spawn.run_capture(
        services,
        record,
        spawn.StartSpec(kind="test", argv=(sys.executable, "-c", code)),
    )
    child = json.loads(done.stdout)
    assert not set(DENIED) & set(child)
    assert not any(value in done.stdout.decode() for value in canaries.values())
    assert "OTHER_SECRET" not in child and "AWS_SECRET_ACCESS_KEY" not in child
    assert {"PATH", "HOME", "LANG", "LC_ALL"} <= set(child)
    assert set(child) <= {
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "TZ",
        "TERM",
        "SHELL",
        "USER",
        "LC_CTYPE",
        "LC_MESSAGES",
    }

    environment = spawn.child_environment(record, services.host_env, {})
    assert not set(DENIED) & set(environment)
    assert (
        hosts.refusal_code(
            lambda: spawn.child_environment(
                record, services.host_env, {"GITHUB_TOKEN": "x"}
            )
        )
        == WORKSPACE_FORBIDDEN
    )
    assert (
        hosts.refusal_code(
            lambda: spawn.run_capture(
                services,
                record,
                spawn.StartSpec(
                    kind="test",
                    argv=(sys.executable, "-c", "pass"),
                    env={"NPM_TOKEN": "x"},
                ),
            )
        )
        == WORKSPACE_FORBIDDEN
    )
    assert all(secrets.is_forbidden(name) for name in DENIED)
    assert not secrets.is_forbidden("API_KEY") and not secrets.is_forbidden(
        "RELEASE_NOTES"
    )


# spec: RM-WORKSPACE-HOST-R010.2
def a_secret_reference_named_like_a_forge_credential_refuses(host, api):
    services, manager = host
    for name in ("GITHUB_TOKEN", "pypi_token", "MY_RELEASE_KEY", "GH_TOKEN_OTHER"):
        code = hosts.refusal_code(
            lambda n=name: hosts.open_workspace(
                api, key=f"k-{n}", secret_refs={n: "env://ANYTHING"}
            )
        )
        assert code == WORKSPACE_FORBIDDEN
    assert manager.calls == [] and services.workspaces.list(hosts.TENANT) == []
