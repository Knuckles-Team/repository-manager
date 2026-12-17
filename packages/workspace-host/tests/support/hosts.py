"""A host under test: real stores and files, a recorded manager, a controlled environment."""

from __future__ import annotations

import os
import stat
import sys
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from glebe_connector.api_client import WorkspaceApi
from glebe_connector.checkout import CheckoutPort
from glebe_connector.errors import Refusal
from glebe_connector.services import Services
from glebe_connector.settings import Location, Settings
from scion_sdk.identity import ActorContext, ActorType, use_actor

TENANT = "tenant-a"
PYTHON = sys.executable


class RecordedManager:
    """The manager's ``rm_workspace_checkout`` as a recorded port, backed by real directories."""

    def __init__(self, base: Path) -> None:
        self.base = base
        self.calls: list[dict[str, Any]] = []
        self.failure: Exception | None = None
        self._leases: dict[str, dict[str, Any]] = {}

    def call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append({"tool": tool, **arguments})
        if self.failure is not None:
            raise self.failure
        action = arguments["action"]
        if action == "allocate":
            key = arguments["idempotency_key"]
            if key not in self._leases:
                path = self.base / f"checkout-{len(self._leases)}"
                path.mkdir(parents=True)
                self._leases[key] = {
                    "checkout_id": f"co-{len(self._leases)}",
                    "path": str(path),
                    "branch": arguments["branch"],
                    "fence_token": "fence-" + os.urandom(6).hex(),
                    "lease_expires_at": "2099-01-01T00:00:00+00:00",
                }
            return dict(self._leases[key])
        if action == "heartbeat":
            return {"lease_expires_at": "2099-01-01T00:00:01+00:00"}
        return {"removed": True}

    def actions(self) -> list[str]:
        return [call["action"] for call in self.calls]


def host_environment(tmp_path: Path, **extra: str) -> dict[str, str]:
    """The environment of the host process under test."""
    return {
        "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "LANG": "C.UTF-8",
        **extra,
    }


def make_services(
    tmp_path: Path,
    manager: RecordedManager | None = None,
    host_env: Mapping[str, str] | None = None,
    tenant: str = TENANT,
    location: Location = "local",
) -> tuple[Services, RecordedManager]:
    """A fully wired host in ``tmp_path``; the state directory is owner-only."""
    manager = manager or RecordedManager(tmp_path / "checkouts")
    settings = Settings(
        tenant=tenant,
        location=location,
        state_dir=tmp_path / "state",
        lease_ttl_s=3600,
    )
    services = Services.build(
        settings,
        port=CheckoutPort(manager),
        host_env=host_env if host_env is not None else host_environment(tmp_path),
        machine="machine-under-test",
    )
    return services, manager


def human(actor_id: str = "alice", tenant: str = TENANT) -> ActorContext:
    """An authenticated acting user."""
    return ActorContext(
        actor_id=actor_id,
        actor_type=ActorType.HUMAN,
        tenant_id=tenant,
        authenticated=True,
    )


def service(tenant: str = TENANT) -> ActorContext:
    """An authenticated service principal."""
    return ActorContext(
        actor_id="ingest-runner",
        actor_type=ActorType.AUTOMATED_SERVICE,
        tenant_id=tenant,
        authenticated=True,
    )


@contextmanager
def serving(tenant: str = TENANT):
    """Bind a service principal for the calls inside the block."""
    with use_actor(service(tenant)):
        yield


@contextmanager
def acting(actor_id: str = "alice", tenant: str = TENANT):
    """Bind an acting user for the calls inside the block."""
    with use_actor(human(actor_id, tenant)):
        yield


def open_workspace(
    api: WorkspaceApi, key: str = "open-1", repository: str = "repo", **kwargs: Any
):
    """Open a workspace as the bound user."""
    return api.open(repository, "main", key, **kwargs)


def refusal_code(call) -> str:
    """The code of the refusal a call raises; fails the test when it raises none."""
    try:
        call()
    except Refusal as refusal:
        return refusal.code
    raise AssertionError("the call did not refuse")


def canary(prefix: str) -> str:
    """A credential-shaped string built at run time, so no literal secret sits in a test."""
    return prefix + "-" + "".join(chr(97 + (i * 7) % 26) for i in range(24))


def fake_devcontainer(tmp_path):
    """A `devcontainer` stand-in on the host PATH; it logs each call and fails on BROKEN."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    log = tmp_path / "devcontainer.log"
    script = bin_dir / "devcontainer"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, sys, pathlib\n"
        "args = sys.argv[1:]\n"
        f"pathlib.Path({str(log)!r}).open('a').write(args[0] + '\\n')\n"
        "folder = pathlib.Path(args[args.index('--workspace-folder') + 1])\n"
        "text = (folder / '.devcontainer' / 'devcontainer.json').read_text()\n"
        "if 'BROKEN' in text:\n"
        "    sys.exit(3)\n"
        "if args[0] == 'read-configuration':\n"
        "    print(json.dumps({'configuration': {'image': 'base:1', 'remoteEnv': {'FROM_CONTAINER': 'yes'},"
        " 'customizations': {'editor': {'x': 1}}}}))\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return log
