"""Who is calling: the tenant and the principal come from the verified channel call only."""

from __future__ import annotations

from dataclasses import dataclass

from glebe_connector.errors import WORKSPACE_FORBIDDEN, WORKSPACE_NOT_FOUND, Refusal
from glebe_connector.models import StoredWorkspace
from glebe_connector.services import Services


@dataclass(frozen=True)
class Identity:
    """The verified caller of a channel open; no message payload can set either field."""

    principal: str
    tenant: str


def workspace_of(
    services: Services, workspace_id: str, identity: Identity
) -> StoredWorkspace:
    """The workspace of ``identity``: another tenant's answers as absent, another principal's as forbidden."""
    if identity.tenant != services.settings.tenant:
        raise Refusal(WORKSPACE_NOT_FOUND, "no such workspace")
    record = services.workspaces.get(workspace_id, identity.tenant)
    if record.principal != identity.principal:
        raise Refusal(WORKSPACE_FORBIDDEN, "the workspace belongs to another principal")
    return record


def require_owner(owner: str, identity: Identity) -> None:
    """Refuse unless ``identity`` is the owner principal of a process."""
    if owner != identity.principal:
        raise Refusal(WORKSPACE_FORBIDDEN, "the terminal belongs to another principal")
