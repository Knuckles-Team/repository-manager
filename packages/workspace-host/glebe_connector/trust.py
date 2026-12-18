"""Workspace trust: a per-principal, per-repository, per-location machine."""

from __future__ import annotations

from glebe_connector.errors import (
    WORKSPACE_STATE_ILLEGAL,
    WORKSPACE_TRUST_STATE_ILLEGAL,
    WORKSPACE_TRUST_REQUIRED,
    Refusal,
)
from glebe_connector.models import (
    State,
    StoredWorkspace,
    Trust,
    TrustEvent,
    TrustRecord,
    Workspace,
)
from glebe_connector.services import Services

#: A principal starts untrusted; nothing is terminal, trust is granted and lost again.
INITIAL = Trust.UNTRUSTED

TRUST_EDGES: dict[tuple[Trust, TrustEvent], Trust] = {
    (Trust.UNTRUSTED, TrustEvent.GRANT): Trust.TRUSTED,
    (Trust.TRUSTED, TrustEvent.REVOKE): Trust.UNTRUSTED,
    (Trust.TRUSTED, TrustEvent.HOST_CHANGED): Trust.UNTRUSTED,
}


def trust_transition(state: Trust, event: TrustEvent) -> Trust:
    """The next trust state; any other pair refuses and changes nothing."""
    try:
        return TRUST_EDGES[(Trust(state), TrustEvent(event))]
    except KeyError:
        raise Refusal(
            WORKSPACE_TRUST_STATE_ILLEGAL, f"{state} does not accept {event}"
        ) from None


def apply_trust_event(
    services: Services,
    principal: str,
    repository: str,
    location: str,
    event: TrustEvent,
) -> TrustRecord:
    """Apply one trust event, store it, mirror it into the workspaces and end processes on loss.

    A Revoke or HostChanged ends every running process of the affected workspaces
    (hang-up, then kill after 5 s).
    """
    current = services.trusts.get(principal, repository, location)
    target = trust_transition(current.state, event)
    saved = services.trusts.save(
        current.model_copy(update={"state": target, "host_id": services.host_id})
    )
    if target is Trust.UNTRUSTED:
        from glebe_connector import spawn

        for workspace in _affected(services, saved):
            spawn.kill_all(workspace.id)
    return saved


def _affected(services: Services, record: TrustRecord) -> list[StoredWorkspace]:
    return [
        w
        for w in services.workspaces.list(services.settings.tenant)
        if w.principal == record.principal
        and w.repository == record.repository
        and w.location == record.location
    ]


def served_trust(services: Services, workspace: StoredWorkspace) -> Trust:
    """The trust of a workspace, read from the trust table on every call.

    The table is the only stored copy; a record of another host identity reads Untrusted.
    """
    record = services.trusts.get(
        workspace.principal, workspace.repository, workspace.location
    )
    held = record.state is Trust.TRUSTED and record.host_id == services.host_id
    return Trust.TRUSTED if held else Trust.UNTRUSTED


def served(services: Services, workspace: StoredWorkspace) -> Workspace:
    """The caller's view of a stored workspace, with its derived trust."""
    return workspace.served(served_trust(services, workspace))


def host_changed(services: Services) -> list[TrustRecord]:
    """At start, move every Trusted record of another host identity to Untrusted."""
    moved = []
    for record in services.trusts.trusted_at(services.settings.location):
        if record.host_id != services.host_id:
            moved.append(
                apply_trust_event(
                    services,
                    record.principal,
                    record.repository,
                    record.location,
                    TrustEvent.HOST_CHANGED,
                )
            )
    return moved


def require_trusted(services: Services, workspace: StoredWorkspace) -> None:
    """Refuse unless the workspace is Ready and its owner's trust record says Trusted.

    The check reads the trust table, never a caller argument or the mirrored field.
    """
    stored = services.workspaces.get(workspace.id, services.settings.tenant)
    if stored.state is not State.READY:
        raise Refusal(WORKSPACE_STATE_ILLEGAL, f"the workspace is {stored.state}")
    record = services.trusts.get(
        workspace.principal, workspace.repository, workspace.location
    )
    if record.state is not Trust.TRUSTED or record.host_id != services.host_id:
        raise Refusal(WORKSPACE_TRUST_REQUIRED, "the workspace is not trusted")
