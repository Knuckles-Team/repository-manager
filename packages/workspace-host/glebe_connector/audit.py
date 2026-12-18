"""Audit events without content: one append-only file per tenant.

An event holds who did what to which workspace and how it ended. ``emit`` takes only
the typed ``AuditEvent`` draft, so no file content, input byte or secret has a field to
travel in.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from glebe_connector.models import StoredWorkspace
from glebe_connector.services import Services

AuditKind = Literal[
    "workspace.open",
    "workspace.close",
    "trust.change",
    "terminal.open",
    "terminal.close",
    "task.run",
    "port.forward",
]
Outcome = Literal["ok", "refused", "failed"]


class AuditEvent(BaseModel):
    """One audit event; it has no content field."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    seq: int
    ts: str
    kind: AuditKind
    workspace_id: str
    tenant: str
    principal: str
    outcome: Outcome
    exit_code: int | None = None


_LOCK = threading.Lock()


def _path(services: Services, tenant: str) -> str:
    directory = services.settings.state_dir / "audit"
    directory.mkdir(parents=True, exist_ok=True)
    return str(directory / f"{tenant}.jsonl")


def _next_seq(path: str) -> int:
    try:
        with open(path, "rb") as handle:
            return sum(1 for _ in handle) + 1
    except FileNotFoundError:
        return 1


def emit(
    services: Services,
    kind: AuditKind,
    workspace: StoredWorkspace,
    outcome: Outcome,
    exit_code: int | None = None,
) -> AuditEvent:
    """Append one event for ``workspace`` and return it."""
    path = _path(services, workspace.tenant)
    with _LOCK:
        event = AuditEvent(
            id=uuid.uuid4().hex,
            seq=_next_seq(path),
            ts=datetime.now(UTC).isoformat(),
            kind=kind,
            workspace_id=workspace.id,
            tenant=workspace.tenant,
            principal=workspace.principal,
            outcome=outcome,
            exit_code=exit_code,
        )
        descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(event.model_dump(), separators=(",", ":")) + "\n")
    return event


def read(
    services: Services, tenant: str, after_seq: int = 0, limit: int = 100
) -> list[AuditEvent]:
    """The events of ``tenant`` after ``after_seq``, oldest first, at most ``limit``."""
    try:
        with open(_path(services, tenant), encoding="utf-8") as handle:
            events = [AuditEvent.model_validate_json(line) for line in handle]
    except FileNotFoundError:
        return []
    return [event for event in events if event.seq > after_seq][:limit]
