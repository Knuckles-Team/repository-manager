"""The workspace state machine: one edge table, one transition function."""

from __future__ import annotations

import base64
import hashlib
import logging
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any

from glebe_connector import environment, secrets, spawn
from glebe_connector.checkout import fence_digest
from glebe_connector.errors import (
    WORKSPACE_LOCATION_UNREACHABLE,
    WORKSPACE_STATE_ILLEGAL,
    Refusal,
)
from glebe_connector.idempotency import digest
from glebe_connector.models import Event, State, StoredWorkspace, Trust
from glebe_connector.services import Services
from glebe_connector.store import WorkspaceStore

_LOG = logging.getLogger(__name__)

#: A workspace starts absent and ends stopped.
INITIAL = State.ABSENT
TERMINALS = (State.STOPPED,)

EDGES: dict[tuple[State, Event], State] = {
    (State.ABSENT, Event.OPEN): State.PROVISIONING,
    (State.PROVISIONING, Event.PROVISIONED): State.READY,
    (State.PROVISIONING, Event.PROVISION_FAILED): State.FAILED,
    (State.PROVISIONING, Event.STOP): State.STOPPED,
    (State.READY, Event.SUSPEND): State.SUSPENDED,
    (State.SUSPENDED, Event.RESUME): State.READY,
    (State.SUSPENDED, Event.RESUME_FAILED): State.FAILED,
    (State.READY, Event.FAIL): State.FAILED,
    (State.FAILED, Event.RETRY): State.PROVISIONING,
    (State.READY, Event.STOP): State.STOPPED,
    (State.SUSPENDED, Event.STOP): State.STOPPED,
    (State.FAILED, Event.STOP): State.STOPPED,
}

#: A hook receives the workspace id when the workspace enters Stopped.
StopHook = Callable[[str], None]

_stop_hooks: list[StopHook] = []


def transition(state: State, event: Event) -> State:
    """The next state of ``state`` under ``event``; any other pair refuses."""
    try:
        return EDGES[(State(state), Event(event))]
    except KeyError:
        raise Refusal(
            WORKSPACE_STATE_ILLEGAL, f"{state} does not accept {event}"
        ) from None


def register_stop_hook(hook: StopHook) -> None:
    """Run ``hook`` when a workspace enters Stopped; hooks run in registration order."""
    _stop_hooks.append(hook)


def clear_stop_hooks() -> None:
    """Forget every registered hook (a test seam and a restart)."""
    _stop_hooks.clear()


def run_stop_hooks(workspace_id: str) -> None:
    """Run the registered hooks, then end every process of the workspace last."""
    for hook in list(_stop_hooks):
        hook(workspace_id)
    spawn.kill_all(workspace_id)


def apply_event(
    store: WorkspaceStore,
    record: StoredWorkspace,
    event: Event,
    updates: Mapping[str, Any] | None = None,
) -> StoredWorkspace:
    """Apply one legal transition, store the new state and run the stop hooks on Stopped."""
    target = transition(record.state, event)
    saved = store.save(
        record.model_copy(
            update={
                **(updates or {}),
                "state": target,
                "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        )
    )
    if target is State.STOPPED:
        run_stop_hooks(saved.id)
    return saved


def workspace_id(tenant: str, principal: str, idempotency_key: str) -> str:
    """The 26-character id of a workspace; one key opens one workspace, so a retry is the same."""
    raw = hashlib.sha256(f"{tenant}\0{principal}\0{idempotency_key}".encode()).digest()
    return base64.b32encode(raw[:16]).decode().rstrip("=")


def open(
    services: Services,
    principal: str,
    repository: str,
    branch: str,
    idempotency_key: str,
    base: str = "",
    location: str | None = None,
    secret_refs: Mapping[str, str] | None = None,
) -> StoredWorkspace:
    """Lease one checkout and move the workspace from Absent through Provisioning to Ready.

    A retry with the same ``idempotency_key`` returns the same workspace.

    Raises:
        Refusal: ``WORKSPACE_FORBIDDEN`` or ``REFERENCE_UNRESOLVED`` for a bad
            reference (before any state changes); ``WORKSPACE_LOCATION_UNREACHABLE``
            when the manager cannot lease (the workspace is then Failed);
            ``WORKSPACE_STATE_ILLEGAL`` for a key reused with other parameters.
    """
    settings = services.settings
    targets, views = secrets.validate_refs(secret_refs or {})
    if location not in (None, settings.location):
        raise Refusal(
            WORKSPACE_LOCATION_UNREACHABLE, f"this host serves {settings.location}"
        )
    params = digest(
        {
            "principal": principal,
            "repository": repository,
            "branch": branch,
            "base": base,
            "refs": sorted(targets),
        }
    )
    wid = workspace_id(settings.tenant, principal, idempotency_key)

    def provision() -> str:
        try:
            existing = services.workspaces.get(wid, settings.tenant)
        except Refusal:
            existing = None
        if existing is not None:
            if existing.state is State.FAILED:
                retried = apply_event(services.workspaces, existing, Event.RETRY)
                _allocate(services, retried, base, idempotency_key)
            return wid
        trust = services.trusts.get(principal, repository, settings.location)
        trusted = trust.state is Trust.TRUSTED and trust.host_id == services.host_id
        record = StoredWorkspace(
            id=wid,
            tenant=settings.tenant,
            repository=repository,
            branch=branch,
            location=settings.location,
            state=State.ABSENT,
            trust=Trust.TRUSTED if trusted else Trust.UNTRUSTED,
            secret_refs=views,
            secret_targets=targets,
            principal=principal,
        )
        record = apply_event(services.workspaces, record, Event.OPEN)
        _allocate(services, record, base, idempotency_key)
        return record.id

    stored = services.idempotency.run(
        idempotency_key,
        "workspace.open",
        params,
        provision,
        lambda: Refusal(
            WORKSPACE_STATE_ILLEGAL, "idempotency_key reused with other parameters"
        ),
    )
    return services.workspaces.get(stored, settings.tenant)


def _allocate(
    services: Services, record: StoredWorkspace, base: str, idempotency_key: str
) -> StoredWorkspace:
    settings = services.settings
    try:
        checkout = services.port.allocate(
            settings.tenant,
            record.principal,
            record.repository,
            record.branch,
            base,
            settings.location,
            settings.lease_ttl_s,
            idempotency_key,
        )
    except Refusal:
        apply_event(services.workspaces, record, Event.PROVISION_FAILED)
        raise
    ready = apply_event(
        services.workspaces,
        record,
        Event.PROVISIONED,
        {
            "root": checkout.path,
            "checkout_id": checkout.checkout_id,
            "fence_token": checkout.fence_token,
        },
    )
    services.leases.start(ready.id, ready.checkout_id, ready.fence_token)
    _LOG.info(
        "workspace ready id=%s fence=%s", ready.id, fence_digest(ready.fence_token)
    )
    try:
        environment.resolve(services, ready)
    except Refusal:
        pass  # the stored status is `unresolved`; the open itself succeeded
    return services.workspaces.get(ready.id, settings.tenant)


def close(services: Services, workspace_id: str) -> StoredWorkspace:
    """Stop the workspace, end its processes and release the checkout.

    The state is Stopped before the release is attempted; a release the manager
    cannot take leaves the lease to expire and a dirty checkout keeps its work.
    """
    record = services.workspaces.get(workspace_id, services.settings.tenant)
    services.leases.stop(record.id)
    stopped = apply_event(services.workspaces, record, Event.STOP)
    if stopped.checkout_id:
        try:
            services.port.release(stopped.checkout_id, stopped.fence_token)
        except Refusal as refusal:
            _LOG.warning(
                "checkout release refused id=%s code=%s", stopped.id, refusal.code
            )
    return stopped
