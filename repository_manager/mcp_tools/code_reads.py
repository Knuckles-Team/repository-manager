"""Code reads served from the graph engine.

CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R004: the file, tree, blame and
search tools read through the engine's served source surface -- the graph
engine tree read and the code graph (``MEDULLA-SDLC-R012``,
``MEDULLA-SCM-R004``) -- for any repository the engine holds. A local clone
in the registered workspace is used only for a repository the engine does not
hold yet: the engine answering ``not_found`` is the one signal that triggers
the clone. When the engine is unreachable (``transport_unavailable``) or
refuses for any other reason, the tool reports the refusal -- never a silent
local-only downgrade.

Each tool names the source that answered (``engine`` or ``clone``) so a
caller can see exactly which side served the read.

Ingest side of the row: ``repository_ingest_repositories`` submits every
listed repository through ``SourceIngest`` -- ``kg_ingest.ingest_repositories``
maps the enumeration refs to typed records and submits them through
``KnowledgeIngest.submit``, whose transport is the SDK's
``SourceIngestChannel`` (the engine's ``SourceIngest`` method). The row's
ingest clause is therefore satisfied by the existing binding; the proof is
``tests/test_graph_reads.py::test_repositories_submit_through_source_ingest``.
"""

from __future__ import annotations

import base64
import hashlib
import shutil
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field
from scion_sdk.source.client import (
    BlameRequest,
    BlobRequest,
    SourceClient,
    SourceRefusedError,
    TreeRequest,
)

from repository_manager.mcp_tools.context import McpToolContext
from repository_manager.mcp_tools.source import (
    TransportFactory,
    _ArboraSourceTransport,
    _refusal,
)

_READ = ToolAnnotations.model_validate(
    {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
    }
)

#: Search pages the engine tree before giving up on a complete listing.
_MAX_SEARCH_PAGES = 50
#: One tree page of a search sweep; the SDK caps pages at 1000 entries.
_SEARCH_PAGE_SIZE = 1000


#: The git executable resolved through PATH: a bare ``git`` argv element is a
#: partial path, so every call goes through this resolved absolute path.
_TRUSTED_GIT = shutil.which("git") or "git"


def _git(root: Path, *args: str) -> bytes | None:
    """One git CLI call inside *root*; stdout bytes, ``None`` on failure."""
    proc = subprocess.run(
        [_TRUSTED_GIT, "-C", str(root), *args],
        capture_output=True,
        check=False,
    )
    return proc.stdout if proc.returncode == 0 else None


def _is_oid(value: str) -> bool:
    """True for a lowercase Git SHA-1/SHA-256 object id."""
    return len(value) in {40, 64} and all(char in "0123456789abcdef" for char in value)


def _clone_root(repository: str, context: McpToolContext | None) -> Path | None:
    """The registered clone of *repository*, or ``None`` when there is none."""
    if context is None:
        return None
    try:
        resolved = context.resolve_repo_dir(context.get_git_instance(), repository)
    except Exception:
        return None
    if not resolved:
        return None
    path = Path(str(resolved))
    return path if (path / ".git").exists() else None


async def _fallback_or_refusal(
    exc: SourceRefusedError,
    repository: str,
    context: McpToolContext | None,
    git_read: Callable[[Path], dict[str, Any] | None],
) -> dict[str, Any]:
    """Clone fallback on the engine's ``not_found``; every other refusal passes."""
    if exc.reason != "not_found":
        return _refusal(exc)
    root = _clone_root(repository, context)
    if root is None:
        return _refusal(exc)
    result = git_read(root)
    if result is None:
        return _refusal(exc)
    return {"status": "ok", "source": "clone", **result}


def _git_file(root: Path, ref: str, path: str) -> dict[str, Any] | None:
    content = _git(root, "show", f"{ref}:{path}")
    if content is None:
        return None
    return {
        "path": path,
        "digest": hashlib.sha256(content).hexdigest(),
        "content_base64": base64.b64encode(content).decode(),
        "revision": ref,
    }


def _git_tree(root: Path, ref: str, prefix: str) -> dict[str, Any] | None:
    args = ["ls-tree", "-r", "-l", ref]
    if prefix:
        args += ["--", prefix]
    listing = _git(root, *args)
    if listing is None:
        return None
    entries: list[dict[str, Any]] = []
    for line in listing.decode().splitlines():
        meta, _, path = line.partition("\t")
        fields = meta.split()
        if len(fields) < 4 or not path:
            continue
        size = fields[3] if fields[3].isdigit() else "0"
        entries.append(
            {
                "path": path,
                "mode": fields[0],
                "digest": fields[2],
                "size": int(size),
            }
        )
    return {"entries": entries, "revision": ref}


def _blame_blocks(raw: str) -> Iterator[tuple[str, str, int, int]]:
    """Yield ``(revision, author, first_line, line_count)`` per blame block."""
    revision = author = ""
    first = 0
    count = 0
    for line in raw.splitlines():
        if line.startswith("\t"):
            count += 1
            continue
        if line.startswith(" "):
            continue
        if line.startswith("author "):
            author = line[7:]
            continue
        parts = line.split()
        if len(parts) == 4 and _is_oid(parts[0]):
            if revision:
                yield revision, author, first, count
            revision, first, count = parts[0], int(parts[2]), 0
    if revision:
        yield revision, author, first, count


def _git_blame(root: Path, ref: str, path: str) -> dict[str, Any] | None:
    raw = _git(root, "blame", "--line-porcelain", ref, "--", path)
    if raw is None:
        return None
    lines: list[dict[str, Any]] = []
    for revision, author, first, count in _blame_blocks(raw.decode()):
        for offset in range(count):
            lines.append(
                {"line": first + offset, "revision": revision, "author": author}
            )
    return {"lines": lines, "revision": ref}


def _git_search(root: Path, ref: str, query: str) -> dict[str, Any] | None:
    listing = _git(root, "ls-tree", "-r", "--name-only", ref)
    if listing is None:
        return None
    needle = query.lower()
    matches = [path for path in listing.decode().splitlines() if needle in path.lower()]
    return {"matches": matches, "ref": ref}


async def _engine_search(
    client: SourceClient, repository: str, ref: str, query: str
) -> list[str]:
    """Path matches across the engine's paged tree listing of *ref*."""
    matches: list[str] = []
    continuation: str | None = None
    for _ in range(_MAX_SEARCH_PAGES):
        page = await client.tree(
            TreeRequest(
                repository_id=repository,
                ref=ref,
                path_prefix=None,
                page_size=_SEARCH_PAGE_SIZE,
                continuation=continuation,
            )
        )
        needle = query.lower()
        matches.extend(
            entry.path for entry in page.entries if needle in entry.path.lower()
        )
        continuation = page.continuation
        if continuation is None:
            break
    return matches


def register_code_read_tools(
    mcp: FastMCP,
    *,
    context: McpToolContext | None = None,
    transport_factory: TransportFactory | None = None,
) -> None:
    """Register the four code-read tools (R004)."""
    make_transport = transport_factory or _ArboraSourceTransport

    def client() -> SourceClient:
        return SourceClient(make_transport())

    @mcp.tool(tags={"code_reads"}, annotations=_READ)
    async def repository_file(
        repository: str = Field(description="Registered repository identity."),
        ref: str = Field(description="Branch, tag or revision to read at."),
        path: str = Field(description="Repository-relative file path."),
    ) -> dict[str, Any]:
        """Read one file at a ref from the engine; clone only when absent."""
        try:
            page = await client().blob(
                BlobRequest(repository_id=repository, ref=ref, path=path)
            )
        except SourceRefusedError as exc:
            return await _fallback_or_refusal(
                exc, repository, context, lambda root: _git_file(root, ref, path)
            )
        return {
            "status": "ok",
            "source": "engine",
            "path": page.path,
            "digest": page.digest,
            "content_base64": base64.b64encode(page.content).decode(),
            "revision": page.provenance.revision,
        }

    @mcp.tool(tags={"code_reads"}, annotations=_READ)
    async def repository_tree(
        repository: str = Field(description="Registered repository identity."),
        ref: str = Field(description="Branch, tag or revision to read at."),
        path: str = Field(description="Path prefix whose subtree to list."),
    ) -> dict[str, Any]:
        """List a revision's tree from the engine; clone only when absent."""
        try:
            page = await client().tree(
                TreeRequest(repository_id=repository, ref=ref, path_prefix=path or None)
            )
        except SourceRefusedError as exc:
            return await _fallback_or_refusal(
                exc, repository, context, lambda root: _git_tree(root, ref, path)
            )
        return {
            "status": "ok",
            "source": "engine",
            "entries": [entry.model_dump(mode="json") for entry in page.entries],
            "continuation": page.continuation,
            "revision": page.provenance.revision,
        }

    @mcp.tool(tags={"code_reads"}, annotations=_READ)
    async def repository_blame(
        repository: str = Field(description="Registered repository identity."),
        ref: str = Field(description="Branch, tag or revision to blame at."),
        path: str = Field(description="Repository-relative file path."),
    ) -> dict[str, Any]:
        """Blame one file at a ref from the engine; clone only when absent."""
        try:
            page = await client().blame(
                BlameRequest(repository_id=repository, ref=ref, path=path)
            )
        except SourceRefusedError as exc:
            return await _fallback_or_refusal(
                exc, repository, context, lambda root: _git_blame(root, ref, path)
            )
        return {
            "status": "ok",
            "source": "engine",
            "lines": [line.model_dump(mode="json") for line in page.lines],
            "continuation": page.continuation,
            "revision": page.provenance.revision,
        }

    @mcp.tool(tags={"code_reads"}, annotations=_READ)
    async def repository_search(
        repository: str = Field(description="Registered repository identity."),
        query: str = Field(
            description="Case-insensitive substring matched against paths."
        ),
        ref: str = Field(
            default="HEAD", description="Revision whose tree is searched."
        ),
    ) -> dict[str, Any]:
        """Search repository paths through the engine's tree read.

        The engine's served source surface lists trees; content-level search
        belongs to the engine's code graph and is not served as a source
        operation, so this tool searches the paths the engine holds. The
        registered clone answers the same path search when the engine does
        not hold the repository yet.
        """
        try:
            matches = await _engine_search(client(), repository, ref, query)
        except SourceRefusedError as exc:
            return await _fallback_or_refusal(
                exc,
                repository,
                context,
                lambda root: _git_search(root, ref, query),
            )
        return {"status": "ok", "source": "engine", "matches": matches, "ref": ref}

    return None
