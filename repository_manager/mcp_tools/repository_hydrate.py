"""Served repository hydration through the SDK transport.

CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R003: the connector serves
``rm_repository_hydrate``, which hydrates one registered workspace repository
into the graph engine. The tool builds the SDK's
:class:`~scion_sdk.repository.local_git.LocalGitRepositoryProvider` for the
repository's checkout, resolves the requested ``ref`` to the provider's
immutable revision, and calls
:func:`scion_sdk.repository.index_repository_snapshot` with the engine client
-- the sole hydration path (SCION-REPOSITORY-TRANSPORT-R002), so the connector
adds no engine call of its own.

The snapshot port the transport pages (``fetch_page``) is connector-owned
Git access: :class:`_SnapshotPages` adapts the SDK ref-walk provider's tree
listing and blob reads into ``RepositoryPage`` file batches. The receipt the
SDK returns carries the revision, the batch count and the manifest digest;
those are the fields this tool reports.

The tool writes engine records through the SDK only, so it carries no
read-only hint. Refusals: ``REPOSITORY_UNKNOWN`` for an unregistered
repository, ``REF_UNRESOLVED`` for a ref that does not resolve to an
immutable revision, and ``ENGINE_UNAVAILABLE`` when no engine client can be
reached -- a failure, never a silent local-only path.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

from fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field
from scion_sdk.repository import (
    LocalGitRepositoryProvider,
    RepositoryFile,
    RepositoryPage,
    RepositoryRevision,
    index_repository_snapshot,
)

from repository_manager.mcp_tools.context import McpToolContext

_WRITE = ToolAnnotations.model_validate(
    {
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": True,
    }
)

#: An async factory returning the caller's engine client.
ClientFactory = Callable[[], Coroutine[Any, Any, Any]]


class _HydrateRefusal(Exception):
    """One domain refusal of the hydration tool, with its wire reason."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail


def _sha256(content: bytes) -> str:
    return f"sha256:{hashlib.sha256(content).hexdigest()}"


class _SnapshotPages:
    """The connector-owned snapshot port over the SDK ref-walk provider.

    ``index_repository_snapshot`` pages a ``RepositorySnapshotProvider``; the
    SDK's local Git provider is a ref-walk provider (``list_tree`` +
    ``fetch_blob``). This adapter is that one seam: each page walks the
    revision's tree entries and reads their blobs, binding every file to the
    exact immutable revision the transport requested.
    """

    name = "local-git"

    def __init__(self, walk: LocalGitRepositoryProvider) -> None:
        self._walk = walk
        self.authentication = walk.authentication

    async def fetch_page(
        self,
        revision: RepositoryRevision,
        *,
        cursor: str | None,
        page_size: int,
    ) -> RepositoryPage:
        page = await self._walk.list_tree(revision, cursor=cursor, page_size=page_size)
        files = []
        for entry in page.entries:
            content = await self._walk.fetch_blob(revision, entry.blob_id)
            files.append(
                RepositoryFile(
                    path=entry.path, blob_digest=_sha256(content), content=content
                )
            )
        return RepositoryPage(
            revision=revision, files=tuple(files), next_cursor=page.next_cursor
        )


async def _default_engine_client() -> Any:
    """Connect the engine client the process is configured to reach.

    Mirrors the SDK's own ingest connection (``scion_sdk.ingest``): the
    endpoint, secret reference and graph come from settings, and an unreachable
    or unconfigured engine is a failure, never a local-only fallback.
    """
    from medulla.client import MedullaClient
    from scion_sdk.credentials.resolution import resolve_secret_reference
    from scion_sdk.ingest import EngineSettings

    settings = EngineSettings.from_settings()
    if settings is None:
        raise _HydrateRefusal("ENGINE_UNAVAILABLE", "no engine endpoint is configured")
    try:
        secret = resolve_secret_reference(settings.auth_secret_ref, None)
        return await MedullaClient.connect(
            auth_secret=secret,
            graph_name=settings.graph,
            verified_context=settings.verified_context(),
            **settings.address(),
        )
    except _HydrateRefusal:
        raise
    except Exception as exc:
        raise _HydrateRefusal("ENGINE_UNAVAILABLE", str(exc)) from exc


def _is_checkout(path: Path) -> bool:
    """True when *path* holds a git checkout (``.git`` dir or worktree file)."""
    return (path / ".git").exists()


def _resolve_root(repository_id: str, context: McpToolContext | None) -> Path:
    """Resolve *repository_id* to its registered checkout or refuse."""
    candidates = [Path(repository_id).expanduser()]
    if context is not None:
        try:
            resolved = context.resolve_repo_dir(
                context.get_git_instance(), repository_id
            )
        except Exception:
            resolved = None
        if resolved:
            candidates.append(Path(str(resolved)).expanduser())
    for candidate in candidates:
        if _is_checkout(candidate):
            return candidate.resolve()
    raise _HydrateRefusal(
        "REPOSITORY_UNKNOWN", f"no registered checkout for {repository_id!r}"
    )


async def _resolve_revision(
    provider: LocalGitRepositoryProvider, ref: str
) -> RepositoryRevision:
    """Pin *ref* to the provider's immutable revision or refuse.

    A ref matches a listed branch or tag by full name, by its short name, or
    by the revision it names; a bare object id that no ref names is resolved
    through Git itself so a detached commit hydrates too.
    """
    for item in await provider.list_refs():
        short = item.name.rsplit("/", 1)[-1]
        if ref in (item.name, short) or item.revision.revision_id == ref:
            return item.revision
    resolved = _rev_parse(provider.root, ref)
    if resolved is None:
        raise _HydrateRefusal("REF_UNRESOLVED", f"{ref!r} does not resolve")
    commit, tree = resolved
    return RepositoryRevision(
        provider=provider.name,
        repository_id=provider.repository_id,
        revision_id=commit,
        tree_id=tree,
    )


#: The git executable resolved through PATH: a bare ``git`` argv element is a
#: partial path, so every call goes through this resolved absolute path.
_TRUSTED_GIT = shutil.which("git") or "git"


def _rev_parse(root: Path, ref: str) -> tuple[str, str] | None:
    """``(commit, tree)`` of *ref*, or ``None`` when it does not resolve."""
    proc = subprocess.run(
        [
            _TRUSTED_GIT,
            "-C",
            str(root),
            "rev-parse",
            f"{ref}^{{commit}}",
            f"{ref}^{{tree}}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    parts = proc.stdout.split()
    if len(parts) != 2:
        return None
    return parts[0], parts[1]


async def hydrate_repository_for(
    root: Path,
    repository_id: str,
    ref: str,
    make_client: ClientFactory,
) -> dict[str, Any]:
    """The tool's whole computation, free of any MCP surface.

    Raises :class:`_HydrateRefusal` for every domain refusal.
    """
    provider = LocalGitRepositoryProvider(root, repository_id=repository_id)
    revision = await _resolve_revision(provider, ref)
    client = await make_client()
    receipt = await index_repository_snapshot(
        _SnapshotPages(provider), client, revision
    )
    return {
        "status": "ok",
        "repository_id": repository_id,
        "ref": ref,
        "revision": receipt.revision.model_dump(mode="json"),
        "batch_count": len(receipt.batches),
        "manifest_digest": receipt.manifest.fingerprint,
        "files": len(receipt.manifest.files),
        "provider_pages": receipt.provider_pages,
    }


def register_repository_hydrate_tools(
    mcp: FastMCP,
    *,
    context: McpToolContext | None = None,
    client_factory: ClientFactory | None = None,
) -> None:
    """Register the ``rm_repository_hydrate`` tool (R003)."""
    make_client = client_factory or _default_engine_client

    @mcp.tool(tags={"repository_hydrate"}, annotations=_WRITE)
    async def rm_repository_hydrate(
        repository_id: str = Field(
            description=(
                "Registered workspace repository: a name resolved through the "
                "server's workspace, or a path holding a git checkout."
            )
        ),
        ref: str = Field(
            description=(
                "Branch, tag or object id to hydrate; resolved to the "
                "repository's immutable revision."
            )
        ),
    ) -> dict[str, Any]:
        """Hydrate one repository revision into the engine through the SDK.

        Builds the SDK's local Git provider for the registered checkout, pins
        *ref* to its immutable revision and pages every file into the engine
        through ``index_repository_snapshot`` -- the sole hydration path.
        Returns the receipt's revision, batch count and manifest digest.
        """
        try:
            root = _resolve_root(repository_id, context)
            return await hydrate_repository_for(root, repository_id, ref, make_client)
        except _HydrateRefusal as exc:
            return {"status": "refused", "reason": exc.reason, "detail": exc.detail}

    return None
