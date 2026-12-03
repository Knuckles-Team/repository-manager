"""Served source development tools (``specs/source-changesets``).

One tool per ``source.*`` operation (tree, blob, diff, history, blame, commit,
land, revert), each a thin adapter over the SDK ``SourceClient``, plus the git
import, the wave step and the mirror sync that follows a landing. The client
is composed with a transport that carries the authenticated caller; this
module adds no engine call of its own.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field
from scion_sdk.config import setting
from scion_sdk.source.client import (
    BlameRequest,
    BlobRequest,
    ChangeEntry,
    CommitRequest,
    DiffRequest,
    HistoryRequest,
    LandRequest,
    RevertRequest,
    SourceClient,
    SourceRefusedError,
    SourceTransport,
    TreeRequest,
)

from repository_manager.history_identity.discovery import SubprocessGitRunner
from repository_manager.mcp_tools.context import McpToolContext
from repository_manager.source_changesets.importer import import_history
from repository_manager.source_changesets.mirror import mirror_changeset
from repository_manager.source_changesets.models import (
    ImportPlan,
    MirrorTarget,
    SourceChangesetRefused,
)
from repository_manager.source_changesets.wave import wave_step

TransportFactory = Callable[[], SourceTransport]

_READ = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True)
_WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True)
_INGEST = ToolAnnotations(
    readOnlyHint=False, destructiveHint=False, idempotentHint=True
)


class _ArboraSourceTransport:
    """Calls the served ``source_<operation>`` tools of the arbora MCP door."""

    async def call(self, operation: str, payload: Any) -> Any:
        from fastmcp import Client

        url = setting("ARBORA_MCP_URL", "")
        if not url:
            raise RuntimeError("ARBORA_MCP_URL is not configured")
        async with Client(url, auth=setting("ARBORA_MCP_TOKEN", "") or None) as session:
            result = await session.call_tool(f"source_{operation}", dict(payload))
        return result.structured_content


def _refusal(exc: SourceRefusedError, paths: list[str] | None = None) -> dict[str, Any]:
    """Pass the SDK refusal through unchanged; a conflict names the paths."""
    body: dict[str, Any] = {
        "status": "refused",
        "reason": exc.refusal.reason,
        "operation": exc.refusal.operation,
        "operation_id": exc.refusal.operation_id,
    }
    if exc.refusal.reason == "conflict" and paths:
        body["paths"] = paths
    return body


def _typed_refusal(exc: SourceChangesetRefused) -> dict[str, Any]:
    return {"status": "refused", "reason": exc.code.value, "detail": exc.detail}


def _mirror_targets(raw: list[dict[str, str]] | None, repo: str) -> list[MirrorTarget]:
    return [MirrorTarget(repo=repo, **item) for item in raw or []]


def register_source_tools(
    mcp: FastMCP,
    *,
    context: McpToolContext | None = None,
    transport_factory: TransportFactory | None = None,
) -> None:
    """Register the eight ``rm_source_*`` tools, ``rm_source_import`` and the wave step."""
    del context
    make_transport = transport_factory or _ArboraSourceTransport

    def client() -> SourceClient:
        return SourceClient(make_transport())

    def page(model: Any) -> dict[str, Any]:
        return model.model_dump(mode="json")

    @mcp.tool(tags={"source"}, annotations=_READ)
    async def rm_source_tree(
        repository_id: str,
        ref: str,
        path_prefix: str | None = None,
        page_size: int = 200,
        continuation: str | None = None,
    ) -> dict[str, Any]:
        """List the tree of one revision from the engine."""
        try:
            return page(
                await client().tree(
                    TreeRequest(
                        repository_id=repository_id,
                        ref=ref,
                        path_prefix=path_prefix,
                        page_size=page_size,
                        continuation=continuation,
                    )
                )
            )
        except SourceRefusedError as exc:
            return _refusal(exc)

    @mcp.tool(tags={"source"}, annotations=_READ)
    async def rm_source_blob(
        repository_id: str, ref: str, path: str, digest: str | None = None
    ) -> dict[str, Any]:
        """Read one file of a revision; content is returned base64 encoded."""
        try:
            result = await client().blob(
                BlobRequest(
                    repository_id=repository_id, ref=ref, path=path, digest=digest
                )
            )
        except SourceRefusedError as exc:
            return _refusal(exc)
        body = page(result.model_copy(update={"content": b""}))
        body["content_base64"] = base64.b64encode(result.content).decode("ascii")
        body.pop("content", None)
        return body

    @mcp.tool(tags={"source"}, annotations=_READ)
    async def rm_source_diff(
        repository_id: str,
        ref: str,
        base_ref: str,
        path_prefix: str | None = None,
        page_size: int = 200,
        continuation: str | None = None,
    ) -> dict[str, Any]:
        """Diff one revision against a base revision."""
        try:
            return page(
                await client().diff(
                    DiffRequest(
                        repository_id=repository_id,
                        ref=ref,
                        base_ref=base_ref,
                        path_prefix=path_prefix,
                        page_size=page_size,
                        continuation=continuation,
                    )
                )
            )
        except SourceRefusedError as exc:
            return _refusal(exc)

    @mcp.tool(tags={"source"}, annotations=_READ)
    async def rm_source_history(
        repository_id: str,
        ref: str,
        path_prefix: str | None = None,
        page_size: int = 200,
        continuation: str | None = None,
    ) -> dict[str, Any]:
        """List the changeset history of a revision."""
        try:
            return page(
                await client().history(
                    HistoryRequest(
                        repository_id=repository_id,
                        ref=ref,
                        path_prefix=path_prefix,
                        page_size=page_size,
                        continuation=continuation,
                    )
                )
            )
        except SourceRefusedError as exc:
            return _refusal(exc)

    @mcp.tool(tags={"source"}, annotations=_READ)
    async def rm_source_blame(
        repository_id: str,
        ref: str,
        path: str,
        page_size: int = 200,
        continuation: str | None = None,
    ) -> dict[str, Any]:
        """Blame one file of a revision."""
        try:
            return page(
                await client().blame(
                    BlameRequest(
                        repository_id=repository_id,
                        ref=ref,
                        path=path,
                        page_size=page_size,
                        continuation=continuation,
                    )
                )
            )
        except SourceRefusedError as exc:
            return _refusal(exc)

    @mcp.tool(tags={"source"}, annotations=_WRITE)
    async def rm_source_commit(
        repository_id: str,
        branch: str,
        base_revision: str,
        message: str,
        changes: list[dict[str, Any]] = Field(
            description="Each change: path, operation (put or delete), content_base64 or blob_digest."
        ),
        change_id: str | None = None,
    ) -> dict[str, Any]:
        """Commit file changes to a branch as one changeset."""
        entries = tuple(ChangeEntry(**c) for c in changes)
        try:
            return page(
                await client().commit(
                    CommitRequest(
                        repository_id=repository_id,
                        branch=branch,
                        base_revision=base_revision,
                        message=message,
                        changes=entries,
                        change_id=change_id,
                    )
                )
            )
        except SourceRefusedError as exc:
            return _refusal(exc, [e.path for e in entries])

    @mcp.tool(tags={"source"}, annotations=_WRITE)
    async def rm_source_land(
        repository_id: str,
        branch: str,
        target: str,
        change_id: str | None = None,
        repo_path: str | None = None,
        bridge_remote: str | None = None,
        mirror_targets: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Land a branch on a target; with mirror targets, push the landed commit to them."""
        try:
            receipt = await client().land(
                LandRequest(
                    repository_id=repository_id,
                    branch=branch,
                    target=target,
                    change_id=change_id,
                )
            )
        except SourceRefusedError as exc:
            return _refusal(exc)
        body = page(receipt)
        targets = _mirror_targets(mirror_targets, repository_id)
        if targets and repo_path and bridge_remote:
            try:
                mirrored = mirror_changeset(
                    repo_path=Path(repo_path),
                    runner=SubprocessGitRunner(),
                    bridge_remote=bridge_remote,
                    bridge_ref=f"refs/heads/{target}",
                    changeset_id=receipt.revision,
                    targets=targets,
                )
            except SourceChangesetRefused as exc:
                return {**body, "mirror": _typed_refusal(exc)}
            body["mirror"] = [m.model_dump(mode="json") for m in mirrored]
        return body

    @mcp.tool(tags={"source"}, annotations=_WRITE)
    async def rm_source_revert(
        repository_id: str, branch: str, revision: str, change_id: str | None = None
    ) -> dict[str, Any]:
        """Revert one revision on a branch."""
        try:
            return page(
                await client().revert(
                    RevertRequest(
                        repository_id=repository_id,
                        branch=branch,
                        revision=revision,
                        change_id=change_id,
                    )
                )
            )
        except SourceRefusedError as exc:
            return _refusal(exc)

    @mcp.tool(tags={"source"}, annotations=_INGEST)
    async def rm_source_import(
        repository_id: str,
        repo_path: str,
        remote: str = "origin",
        refs: list[str] | None = None,
        first_commit: str | None = None,
        last_commit: str | None = None,
    ) -> dict[str, Any]:
        """Import a repository's git history as engine changesets (incremental)."""
        plan = ImportPlan(
            repo=repository_id,
            remote=remote,
            refs=tuple(refs or ["HEAD"]),
            first_commit=first_commit,
            last_commit=last_commit,
        )
        try:
            receipt = await import_history(
                plan,
                client=client(),
                repo_path=Path(repo_path),
                runner=SubprocessGitRunner(),
            )
        except SourceChangesetRefused as exc:
            return _typed_refusal(exc)
        except SourceRefusedError as exc:
            return _refusal(exc)
        return {
            "status": "ok",
            **receipt.model_dump(mode="json"),
            "digest": receipt.digest,
        }

    @mcp.tool(tags={"source"}, annotations=_WRITE)
    async def rm_source_wave_step(
        wave: str,
        repository_id: str,
        repo_path: str,
        entry_criteria: dict[str, bool],
        remote: str = "origin",
        reverse: bool = False,
        mirror_targets: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Move one repository to engine-primary for a wave, or back to git-primary."""
        try:
            receipt = await wave_step(
                wave=wave,
                plan=ImportPlan(repo=repository_id, remote=remote),
                entry_criteria=entry_criteria,
                client=client(),
                repo_path=Path(repo_path),
                runner=SubprocessGitRunner(),
                mirrors=_mirror_targets(mirror_targets, repository_id),
                reverse=reverse,
            )
        except SourceChangesetRefused as exc:
            return _typed_refusal(exc)
        except SourceRefusedError as exc:
            return _refusal(exc)
        return {
            "status": "ok",
            **receipt.model_dump(mode="json"),
            "digest": receipt.digest,
        }
