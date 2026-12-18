"""The one launcher: every terminal start goes through ``spawn`` and leaves audit events.

The launcher imports no process API. ``spawn`` checks Ready and trust, resolves the
environment and the secret references, and starts the argv without a shell; the launcher
adds the audit event at the start and at the exit, which hold no input and no value.
"""

from __future__ import annotations

from glebe_connector import audit, spawn
from glebe_connector.audit import AuditKind, Outcome
from glebe_connector.models import StoredWorkspace
from glebe_connector.services import Services

#: The audit kind of each process kind this launcher starts.
_KINDS: dict[str, AuditKind] = {"terminal": "terminal.open"}
_CLOSE: dict[str, AuditKind] = {"terminal": "terminal.close"}


class Launcher:
    """Start one process for a workspace and audit its start and exit."""

    def __init__(self, services: Services) -> None:
        self.services = services

    def start(
        self, workspace: StoredWorkspace, spec: spawn.StartSpec
    ) -> spawn.SpawnedProcess:
        """Start ``spec``; a refusal is audited as ``refused`` and raised unchanged."""
        kind = _KINDS[spec.kind]
        try:
            handle = spawn.spawn(self.services, workspace, spec)
        except BaseException:
            audit.emit(self.services, kind, workspace, "refused")
            raise
        audit.emit(self.services, kind, workspace, "ok")
        return handle

    def finished(
        self, workspace: StoredWorkspace, spec: spawn.StartSpec, exit_code: int | None
    ) -> None:
        """Audit the exit of a process this launcher started."""
        outcome: Outcome = "ok" if exit_code == 0 else "failed"
        audit.emit(self.services, _CLOSE[spec.kind], workspace, outcome, exit_code)
