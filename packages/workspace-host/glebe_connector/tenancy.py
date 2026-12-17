"""One host serves one tenant: a foreign tenant answers as if the workspace did not exist."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from scion_sdk.identity import ActorContext

from glebe_connector.errors import WORKSPACE_FORBIDDEN, WORKSPACE_NOT_FOUND, Refusal
from glebe_connector.settings import Settings


def require_tenant(settings: Settings, actor: ActorContext) -> None:
    """Refuse an acting user of another tenant with the answer of an unknown workspace."""
    if actor.tenant_id != settings.tenant:
        raise Refusal(WORKSPACE_NOT_FOUND, "no such workspace")


def _in_container() -> bool:
    return (
        Path("/.dockerenv").exists()
        or Path("/run/.containerenv").exists()
        or bool(os.environ.get("container"))
    )


def check_identity(
    settings: Settings, euid: int | None = None, in_container: bool | None = None
) -> None:
    """At start, refuse the superuser outside a container and an unsafe state directory.

    Raises:
        Refusal: ``WORKSPACE_FORBIDDEN`` naming the failed check.
    """
    uid = os.geteuid() if euid is None else euid
    container = _in_container() if in_container is None else in_container
    if uid == 0 and not container:
        raise Refusal(WORKSPACE_FORBIDDEN, "the host refuses to run as the superuser")
    info = settings.state_dir.stat()
    if info.st_uid != uid:
        raise Refusal(
            WORKSPACE_FORBIDDEN, "the state directory belongs to another user"
        )
    if stat.S_IMODE(info.st_mode) & 0o077:
        raise Refusal(
            WORKSPACE_FORBIDDEN, "the state directory is group or world accessible"
        )
