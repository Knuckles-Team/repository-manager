"""The workspace API: one public method is one served tool (prefix ``workspace``).

Every method requires an acting user of this host's tenant. Methods are
synchronous; the SDK runs them in a worker thread.
"""

from __future__ import annotations

import builtins
import hashlib
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict

from glebe_connector import environment, facts, files, lifecycle, trust
from glebe_connector.auth import acting_user, service_reader
from glebe_connector.errors import (
    WORKSPACE_STATE_ILLEGAL,
    FileConflict,
    Refusal,
)
from glebe_connector.facts import WorkspaceFact
from glebe_connector.idempotency import digest
from glebe_connector.models import (
    SCHEMA_VERSION,
    CheckoutRef,
    FileEntry,
    FilePage,
    FileRead,
    FileWriteResult,
    RemovedPaths,
    SecretText,
    State,
    StoredWorkspace,
    Trust,
    TrustEvent,
    TrustRecord,
    Workspace,
    decode_content,
)
from glebe_connector.services import Services
from glebe_connector.trust import apply_trust_event

CHANNEL_KINDS = ("watch", "collab", "presence")


class Capabilities(BaseModel):
    """The limits and channel kinds this host serves."""

    model_config = ConfigDict(extra="forbid")

    tenant: str
    location: str
    limits: dict[str, int]
    channels: list[str]
    schema_version: int = SCHEMA_VERSION


class WorkspaceApi:
    """The served surface of the workspace host."""

    def __init__(self, services: Services) -> None:
        self._services = services

    # -- helpers (private: never a tool) -------------------------------------------

    def _actor(self) -> str:
        return acting_user(self._services.settings).actor_id

    def _record(self, workspace_id: str) -> StoredWorkspace:
        self._actor()
        return self._services.workspaces.get(
            workspace_id, self._services.settings.tenant
        )

    def _ready(self, workspace_id: str) -> StoredWorkspace:
        record = self._record(workspace_id)
        if record.state is not State.READY:
            raise Refusal(WORKSPACE_STATE_ILLEGAL, f"the workspace is {record.state}")
        return record

    def _once(
        self, key: str, op: str, params: dict[str, object], call: Callable[[], str]
    ) -> str:
        return self._services.idempotency.run(
            key,
            op,
            digest(params),
            call,
            lambda: FileConflict("idempotency_key reused with other parameters", None),
        )

    # -- workspaces ------------------------------------------------------------------

    def list(self) -> list[Workspace]:
        """List the workspaces of this tenant that the acting user opened."""
        actor = self._actor()
        return [
            trust.served(self._services, w)
            for w in self._services.workspaces.list(self._services.settings.tenant)
            if w.principal == actor
        ]

    def facts(self) -> builtins.list[WorkspaceFact]:
        """Report the facts of every workspace of the caller's tenant (service principals)."""
        service_reader(self._services.settings)
        return [
            WorkspaceFact.model_validate(
                facts.workspace_fact(trust.served(self._services, w))
            )
            for w in self._services.workspaces.list(self._services.settings.tenant)
        ]

    def get(self, workspace_id: str) -> Workspace:
        """Get one workspace record."""
        return trust.served(self._services, self._record(workspace_id))

    def open(
        self,
        repository: str,
        branch: str,
        idempotency_key: str,
        base: str = "",
        location: str | None = None,
        secret_refs: dict[str, str] | None = None,
    ) -> Workspace:
        """Open a workspace: lease one checkout for the repository and branch."""
        actor = self._actor()
        return trust.served(
            self._services,
            lifecycle.open(
                self._services,
                actor,
                repository,
                branch,
                idempotency_key,
                base,
                location,
                secret_refs,
            ),
        )

    def close(self, workspace_id: str) -> Workspace:
        """Close a workspace: end its processes and release its checkout."""
        self._record(workspace_id)
        return trust.served(
            self._services, lifecycle.close(self._services, workspace_id)
        )

    def capabilities(self) -> Capabilities:
        """Get the limits and channel kinds of this host."""
        settings = self._services.settings
        self._actor()
        return Capabilities(
            tenant=settings.tenant,
            location=settings.location,
            limits={
                "list_page": files.PAGE,
                "text_max": settings.text_max,
                "hard_max": settings.hard_max,
                "chunk": settings.chunk,
                "watch_directories": 256,
                "watch_queue": settings.watch_queue,
            },
            channels=list(CHANNEL_KINDS),
        )

    def checkout_ref(self, workspace_id: str) -> CheckoutRef:
        """Get the checkout id and fence token; for the door only, never for a page."""
        record = self._record(workspace_id)
        return CheckoutRef(
            checkout_id=record.checkout_id, fence_token=record.fence_token
        )

    # -- files -------------------------------------------------------------------------

    def files_list(
        self, workspace_id: str, path: str = "", cursor: str | None = None
    ) -> FilePage:
        """List a directory in pages of at most 1000 entries."""
        record = self._ready(workspace_id)
        return files.list_page(record.root, path, cursor, self._services.settings)

    def files_stat(self, workspace_id: str, path: str) -> FileEntry:
        """Get one entry."""
        record = self._ready(workspace_id)
        return files.stat_path(record.root, path, self._services.settings)

    def files_read(
        self,
        workspace_id: str,
        path: str,
        offset: int = 0,
        length: int | None = None,
    ) -> FileRead:
        """Read a byte range of a file."""
        record = self._ready(workspace_id)
        return files.read_range(
            record.root, self._services.settings, path, offset, length
        )

    def _writable(self, workspace_id: str) -> StoredWorkspace:
        """A Ready workspace whose checkout lease is live: the manager heartbeat refuses a lapsed one."""
        record = self._ready(workspace_id)
        if record.checkout_id:
            self._services.port.heartbeat(record.checkout_id, record.fence_token)
        return record

    def files_write(
        self,
        workspace_id: str,
        path: str,
        content: SecretText,
        if_match: str,
        idempotency_key: str,
        encoding: str = "utf-8",
    ) -> FileWriteResult:
        """Write a file atomically; `if_match` is the revision read, or none for a new file."""
        record = self._writable(workspace_id)
        data = decode_content(content, encoding)
        settings = self._services.settings

        def write() -> str:
            result = files.write_atomic(
                record.root,
                settings,
                self._services.locks_dir / record.id,
                path,
                data,
                if_match,
            )
            return result.model_dump_json()

        raw = self._once(
            idempotency_key,
            f"files.write:{record.id}",
            {
                "path": path,
                "if_match": if_match,
                "sha": hashlib.sha256(data).hexdigest(),
            },
            write,
        )
        return FileWriteResult.model_validate_json(raw)

    def files_create(
        self,
        workspace_id: str,
        path: str,
        idempotency_key: str,
        kind: str = "file",
        content: SecretText = "",
        encoding: str = "utf-8",
    ) -> FileEntry:
        """Create a file or a directory; an existing path refuses."""
        record = self._writable(workspace_id)
        data = decode_content(content, encoding)

        def create() -> str:
            entry = files.create(record.root, self._services.settings, path, kind, data)
            return entry.model_dump_json()

        raw = self._once(
            idempotency_key,
            f"files.create:{record.id}",
            {"path": path, "kind": kind, "sha": hashlib.sha256(data).hexdigest()},
            create,
        )
        return FileEntry.model_validate_json(raw)

    def files_delete(
        self,
        workspace_id: str,
        path: str,
        idempotency_key: str,
        recursive: bool = False,
    ) -> RemovedPaths:
        """Delete a file or an empty directory; a non-empty directory needs `recursive`."""
        record = self._writable(workspace_id)

        def delete() -> str:
            return files.delete(record.root, path, recursive).model_dump_json()

        raw = self._once(
            idempotency_key,
            f"files.delete:{record.id}",
            {"path": path, "recursive": recursive},
            delete,
        )
        return RemovedPaths.model_validate_json(raw)

    def files_rename(
        self, workspace_id: str, path: str, new_path: str, idempotency_key: str
    ) -> FileEntry:
        """Rename or move a path inside the root; an existing target refuses."""
        record = self._writable(workspace_id)

        def rename() -> str:
            return files.rename(
                record.root, self._services.settings, path, new_path
            ).model_dump_json()

        raw = self._once(
            idempotency_key,
            f"files.rename:{record.id}",
            {"path": path, "new_path": new_path},
            rename,
        )
        return FileEntry.model_validate_json(raw)

    # -- trust -------------------------------------------------------------------------

    def trust_get(self, workspace_id: str) -> TrustRecord:
        """Get the trust record of the acting user for this workspace."""
        record = self._record(workspace_id)
        return self._services.trusts.get(
            self._actor(), record.repository, record.location
        )

    def trust_set(self, workspace_id: str, event: str) -> TrustRecord:
        """Grant or revoke trust for the acting user, repository and location."""
        record = self._record(workspace_id)
        saved = apply_trust_event(
            self._services,
            self._actor(),
            record.repository,
            record.location,
            TrustEvent(event),
        )
        if saved.state is Trust.TRUSTED:
            self._resolve_environments(saved)
        return saved

    def _resolve_environments(self, trust: TrustRecord) -> None:
        for workspace in self._services.workspaces.list(self._services.settings.tenant):
            if (
                workspace.principal == trust.principal
                and workspace.repository == trust.repository
                and workspace.state is State.READY
            ):
                try:
                    environment.resolve(self._services, workspace)
                except Refusal:
                    pass  # the stored environment status is `unresolved`


__all__ = ["Capabilities", "WorkspaceApi"]
