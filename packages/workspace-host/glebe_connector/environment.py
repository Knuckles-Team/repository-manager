"""Environment resolution in one fixed order: dev container, toolchain manifests, the host.

The host adds no environment format of its own. Resolution starts processes
(the reference container tool), so it runs only in a Trusted workspace and only
through ``spawn``.
"""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from glebe_connector import tools
from glebe_connector.errors import ENVIRONMENT_UNRESOLVED, Refusal
from glebe_connector.models import (
    Environment,
    EnvironmentStatus,
    StoredWorkspace,
    Trust,
)
from glebe_connector.services import Services
from glebe_connector.spawn import Limits, StartSpec, run_capture

CONTAINER_FILES = (".devcontainer/devcontainer.json", ".devcontainer.json")
MANIFESTS = (
    ("rust-toolchain.toml", "rust"),
    (".python-version", "python"),
    (".node-version", "node"),
    ("lean-toolchain", "lean"),
)


@dataclass
class ResolvedEnvironment:
    """The resolved environment for in-process callers; it is never stored or served."""

    environment: Environment
    variables: dict[str, str] = field(default_factory=dict, repr=False)
    customizations: dict[str, object] = field(default_factory=dict, repr=False)


def _container_file(root: Path) -> Path | None:
    for name in CONTAINER_FILES:
        if (root / name).is_file():
            return root / name
    return None


def _manifest_versions(root: Path) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name, key in MANIFESTS:
        path = root / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if name == "rust-toolchain.toml":
            try:
                channel = tomllib.loads(text).get("toolchain", {}).get("channel")
            except tomllib.TOMLDecodeError:
                channel = None
            if isinstance(channel, str):
                versions[key] = channel
        elif text.strip():
            versions[key] = text.strip().splitlines()[0].strip()
    return versions


def _unresolved(detail: str) -> Refusal:
    return Refusal(ENVIRONMENT_UNRESOLVED, detail)


def _run_tool(services: Services, workspace: StoredWorkspace, argv: list[str]) -> bytes:
    path = tools.executable("devcontainer", services.host_env)
    spec = StartSpec(
        kind="environment",
        argv=(path, *argv),
        secret_refs=(),
        limits=Limits(),
    )
    done = run_capture(services, workspace, spec, timeout=600.0)
    if done.returncode != 0:
        raise _unresolved(
            f"devcontainer {argv[0]} failed with status {done.returncode}"
        )
    return done.stdout


def _read_configuration(
    services: Services, workspace: StoredWorkspace
) -> dict[str, object]:
    out = _run_tool(
        services,
        workspace,
        ["read-configuration", "--workspace-folder", workspace.root],
    )
    try:
        document = json.loads(out.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        raise _unresolved("the dev container configuration is not readable") from None
    configuration = (
        document.get("configuration") if isinstance(document, dict) else None
    )
    if not isinstance(configuration, dict):
        raise _unresolved("the dev container configuration is not readable")
    return configuration


def resolve(services: Services, workspace: StoredWorkspace) -> ResolvedEnvironment:
    """Resolve and store the environment of a Ready, Trusted workspace.

    An Untrusted workspace stores ``pending_trust`` and starts nothing. A dev
    container file that fails to parse or build refuses ``ENVIRONMENT_UNRESOLVED``
    and never falls back to a manifest.

    Raises:
        Refusal: ``ENVIRONMENT_UNRESOLVED`` (the stored status becomes ``unresolved``).
    """
    stored = services.workspaces.get(workspace.id, services.settings.tenant)
    trusted = services.trusts.get(stored.principal, stored.repository, stored.location)
    if trusted.state is not Trust.TRUSTED or trusted.host_id != services.host_id:
        _store(services, stored, Environment(status=EnvironmentStatus.PENDING_TRUST))
        return ResolvedEnvironment(Environment(status=EnvironmentStatus.PENDING_TRUST))
    container = _container_file(Path(stored.root))
    try:
        if container is not None:
            resolved = _resolve_container(services, stored)
        else:
            resolved = _resolve_manifests(Path(stored.root))
    except Refusal:
        _store(
            services,
            stored,
            Environment(source="container", status=EnvironmentStatus.UNRESOLVED),
        )
        raise
    _store(services, stored, resolved.environment)
    return resolved


def _resolve_container(
    services: Services, workspace: StoredWorkspace
) -> ResolvedEnvironment:
    configuration = _read_configuration(services, workspace)
    _run_tool(services, workspace, ["up", "--workspace-folder", workspace.root])
    image = configuration.get("image")
    environment = Environment(
        source="container",
        status=EnvironmentStatus.RESOLVED,
        versions={"image": image} if isinstance(image, str) else {},
    )
    custom = configuration.get("customizations")
    return ResolvedEnvironment(
        environment,
        variables=_remote_env(configuration),
        customizations=custom if isinstance(custom, dict) else {},
    )


def _resolve_manifests(root: Path) -> ResolvedEnvironment:
    versions = _manifest_versions(root)
    return ResolvedEnvironment(
        Environment(
            source="manifest" if versions else "host",
            status=EnvironmentStatus.RESOLVED,
            versions=versions,
        )
    )


def _remote_env(configuration: dict[str, object]) -> dict[str, str]:
    remote = configuration.get("remoteEnv")
    if not isinstance(remote, dict):
        return {}
    return {k: v for k, v in remote.items() if isinstance(v, str)}


def variables(services: Services, workspace: StoredWorkspace) -> dict[str, str]:
    """The environment variables of one start; only a container source holds any."""
    stored = services.workspaces.get(workspace.id, services.settings.tenant)
    if stored.environment.source != "container":
        return {}
    return _read_variables(services, stored)


def _read_variables(services: Services, workspace: StoredWorkspace) -> dict[str, str]:
    return _remote_env(_read_configuration(services, workspace))


def _store(
    services: Services, workspace: StoredWorkspace, environment: Environment
) -> None:
    current = services.workspaces.get(workspace.id, services.settings.tenant)
    if current.environment != environment:
        services.workspaces.save(
            current.model_copy(update={"environment": environment})
        )
