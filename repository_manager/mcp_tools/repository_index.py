"""Served repository index tool with incremental state.

CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R002: the connector serves
``index_repository``, which accepts the previous ``RepositoryIndexState`` and
returns index pages for changed files only, in ``syntax`` or ``typed`` mode.
The connector owns Git access; the SDK owns state, paging and receipts.

The tool reads the tracked files of a registered repository, digests them, and
diffs them against the per-file digests of the caller's previous state, which this
connector keeps beside the repository's other arbitration state
(``<git-common-dir>/agent-lanes/repository-index/`` — the same shared, unversioned,
reset-immune directory the merge queue's candidate store lives in). The answer
depends only on the repository and the state the caller passes, so a repeated call
is safe. The ledger is Git-access
bookkeeping, not a second index state: the index state type, its sequence and
every page and receipt shape remain the SDK's (``RepositoryIndexState``,
``IndexPage``, ``FileResolution`` and ``LANGUAGE_MATRIX`` from
``scion_sdk.repository``). The tool writes nothing to the engine.

The SDK worker (``scion_sdk.runner.syncing.sync_stream``, the consumer of
SCION-SOURCE-INGEST-R004.15) passes the previous state through
``McpToolSourceAdapter.extract`` as the ``index_state`` argument; the result
carries the SDK ``IndexPage`` under ``index_page`` so the worker's
``accept_index_page`` can validate it and advance the checkpoint.

Refusals: ``invalid_type_mode`` (a mode outside ``syntax``/``typed``),
``unsupported_language`` (the changed set holds no file the SDK language
matrix covers — there is nothing to index), ``repository_unresolved`` (the
repository names no registered checkout) and ``invalid_index_state`` (the
previous state does not parse or does not belong to this repository). Files
outside the language matrix that DO share the page with supported ones are
not refusals: they appear on the page with reason ``unsupported_language``,
exactly as the SDK delta run pages them.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from fastmcp import FastMCP
from pydantic import Field, ValidationError
from scion_sdk.repository.delta import (
    LANGUAGE_MATRIX,
    FileResolution,
    IndexPage,
)
from scion_sdk.repository.indexing import RepositoryIndexState

from repository_manager.mcp_tools.context import McpToolContext
from repository_manager.tool_effects import READ

#: The arbitration subdirectory holding this connector's digest ledger.
INDEX_STATE_DIRNAME = "repository-index"
#: How many index states per repository keep their digests.
_KEPT_STATES = 16

#: The empty tree's Git object id, used as the layout revision of a repository
#: whose HEAD is unborn (there is no commit to name a revision yet).
_EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


#: The git executable resolved through PATH: a bare ``git`` argv element is a
#: partial path, so every call goes through this resolved absolute path.
_TRUSTED_GIT = shutil.which("git") or "git"


def _git(root: Path, *args: str) -> str:
    """One git CLI call inside *root*; stdout text, raising on failure."""
    proc = subprocess.run(
        [_TRUSTED_GIT, "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"git {args[0]} failed")
    return proc.stdout


def _common_dir(root: Path) -> Path:
    """The repository's shared git directory (worktree-safe)."""
    raw = _git(root, "rev-parse", "--path-format=absolute", "--git-common-dir")
    return Path(raw.strip())


def _ledger_path(root: Path, state: RepositoryIndexState) -> Path:
    """The per-file digests behind one index state of one repository."""
    key = hashlib.sha256(state.model_dump_json().encode()).hexdigest()
    return (
        _common_dir(root) / "agent-lanes" / INDEX_STATE_DIRNAME / f"digests-{key}.json"
    )


def _read_ledger(root: Path, previous: RepositoryIndexState) -> dict[str, str]:
    """The digests *previous* was built from; empty when they are not kept."""
    path = _ledger_path(root, previous)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items()}


def _known(root: Path, previous: RepositoryIndexState | None) -> dict[str, str]:
    """The digests a run compares with; empty for a first run."""
    return _read_ledger(root, previous) if previous else {}


def _write_ledger(
    root: Path, state: RepositoryIndexState, digests: dict[str, str]
) -> None:
    """Keep the digests of *state* beside the older ones, atomically.

    No earlier state is replaced, so the same call gives the same answer again:
    a caller that lost a reply repeats it and loses no changed file. Only the
    newest states are kept; an older one is answered with a full page.
    """
    path = _ledger_path(root, state)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(digests, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    os.replace(temporary, path)
    _drop_old_ledgers(path.parent)


def _drop_old_ledgers(directory: Path) -> None:
    kept = sorted(
        directory.glob("digests-*.json"),
        key=lambda entry: entry.stat().st_mtime_ns,
        reverse=True,
    )
    for stale in kept[_KEPT_STATES:]:
        stale.unlink(missing_ok=True)


def _tracked_files(root: Path) -> tuple[str, ...]:
    """The repository's tracked files, NUL-separated then split safely."""
    listing = _git(root, "ls-files", "-z")
    return tuple(part for part in listing.split("\0") if part)


def _digest_sweep(root: Path) -> tuple[dict[str, str], int]:
    """Path → ``sha256:`` of every tracked file's working-tree bytes.

    Returns the digest map and the largest single file read, which is this
    sweep's honest peak resident bytes.
    """
    digests: dict[str, str] = {}
    peak = 0
    for relative in _tracked_files(root):
        content = (root / relative).read_bytes()
        digests[relative] = f"sha256:{hashlib.sha256(content).hexdigest()}"
        peak = max(peak, len(content))
    return digests, peak


def _changed_digest(
    changed: tuple[str, ...],
    removed: tuple[str, ...],
    current: dict[str, str],
) -> str:
    """Mirror the SDK delta run's changed-files digest formula exactly."""
    body = json.dumps(
        [[path, current[path]] for path in changed] + [[path, ""] for path in removed],
        separators=(",", ":"),
    )
    return f"sha256:{hashlib.sha256(body.encode()).hexdigest()}"


def _language(path: str) -> str | None:
    """The SDK language matrix's language for *path*, if it declares one."""
    return LANGUAGE_MATRIX.get(Path(path).suffix)


def _resolution(path: str) -> FileResolution:
    """One changed file's page entry.

    The connector parses nothing, so a supported file is honestly reported as
    ``syntax_only``; typed resolution belongs to the engine's hydration path,
    and this tool writes nothing.
    """
    language = _language(path)
    if language is None:
        return FileResolution(
            path=path,
            language=None,
            resolution="unsupported",
            reason="unsupported_language",
        )
    return FileResolution(path=path, language=language, resolution="syntax_only")


def _layout_revision(root: Path) -> str:
    """The immutable layout revision: HEAD's tree, or the empty tree."""
    try:
        return _git(root, "rev-parse", "HEAD^{tree}").strip()
    except RuntimeError:
        return _EMPTY_TREE


def _parse_previous(raw: Any, repository: str) -> RepositoryIndexState | None:
    """Validate the worker-supplied previous state, or refuse."""
    if raw is None:
        return None
    try:
        state = RepositoryIndexState.model_validate(raw, strict=False)
    except ValidationError as exc:
        raise _IndexRefusal("invalid_index_state", str(exc)) from exc
    if state.repository != repository:
        raise _IndexRefusal(
            "invalid_index_state",
            f"previous state belongs to {state.repository!r}, not {repository!r}",
        )
    return state


class _IndexRefusal(Exception):
    """One domain refusal of the index tool, with its wire reason."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail


def _changed_and_removed(
    known: dict[str, str], current: dict[str, str]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The ledger delta: changed and removed paths, language-gated."""
    changed = tuple(
        sorted(path for path, digest in current.items() if known.get(path) != digest)
    )
    removed = tuple(sorted(set(known) - set(current)))
    if changed and not any(_language(path) for path in changed):
        raise _IndexRefusal(
            "unsupported_language",
            "the changed files declare no language the SDK matrix covers",
        )
    return changed, removed


def _language_tally(changed: tuple[str, ...]) -> dict[str, int]:
    """Per-language counts over the changed files."""
    languages: dict[str, int] = {}
    for path in changed:
        language = _language(path)
        if language is not None:
            languages[language] = languages.get(language, 0) + 1
    return languages


def index_repository_for(
    root: Path,
    *,
    repository: str,
    index_state: Any = None,
    semantic_mode: str = "syntax",
) -> dict[str, Any]:
    """The tool's whole computation, free of any MCP surface.

    Raises :class:`_IndexRefusal` for every domain refusal and ``RuntimeError``
    when *root* is not a readable git repository.
    """
    if semantic_mode not in ("syntax", "typed"):
        raise _IndexRefusal("invalid_type_mode", semantic_mode)
    # The membership check above has refused every other value; the cast
    # carries that runtime invariant -- the one the SDK's IndexPage demands
    # -- to the type checker.
    mode = cast(Literal["syntax", "typed"], semantic_mode)
    previous = _parse_previous(index_state, repository)
    current, peak = _digest_sweep(root)
    changed, removed = _changed_and_removed(_known(root, previous), current)
    sequence = (previous.sequence + 1) if previous else 1
    page = IndexPage(
        repository=repository,
        sequence=sequence,
        changed_files_digest=_changed_digest(changed, removed, current),
        parser_versions={},
        semantic_mode=mode,
        layout_revision=_layout_revision(root),
        languages=_language_tally(changed),
        peak_resident_bytes=peak,
        released_at=datetime.now(UTC),
        files=tuple(
            sorted((_resolution(path) for path in changed), key=lambda f: f.path)
        ),
    )
    state = page.state()
    _write_ledger(root, state, current)
    return {
        "status": "ok",
        "repository": repository,
        "changed_files": list(changed),
        "removed_files": list(removed),
        "index_page": page.model_dump(mode="json"),
        "index_state": state.model_dump(mode="json"),
    }


def register_repository_index_tools(
    mcp: FastMCP,
    *,
    context: McpToolContext | None = None,
) -> None:
    """Register the ``index_repository`` tool (R002)."""

    @mcp.tool(tags={"repository_index"}, annotations=READ)
    async def index_repository(
        repository: str = Field(
            description=(
                "Registered workspace repository: a name resolved through the "
                "server's workspace, or a path holding a git checkout."
            )
        ),
        index_state: dict[str, Any] | None = Field(
            default=None,
            description=(
                "The previous RepositoryIndexState the SDK worker carries; omit "
                "for the repository's first index run."
            ),
        ),
        semantic_mode: str = Field(
            default="syntax",
            description="Index mode: 'syntax' or 'typed'.",
        ),
        repo_path: str | None = Field(
            default=None,
            description=(
                "Explicit checkout of the repository; overrides workspace "
                "resolution. Used by fixture-driven callers."
            ),
        ),
    ) -> dict[str, Any]:
        """Index a repository's changed files against the previous state.

        Returns the changed-file index pages only: files whose digest differs
        from the given state, the files it removed, and the SDK index
        page and state the run leaves behind. Keeps the per-file digests of
        recent index states inside the Git directory, so a repeated call gives
        the same answer; writes nothing to the engine.
        """
        root = _resolve_root(repository, repo_path, context)
        if root is None:
            return {
                "status": "refused",
                "reason": "repository_unresolved",
                "repository": repository,
            }
        try:
            return index_repository_for(
                root,
                repository=repository,
                index_state=index_state,
                semantic_mode=semantic_mode,
            )
        except _IndexRefusal as exc:
            return {"status": "refused", "reason": exc.reason, "detail": exc.detail}

    return None


def _is_checkout(path: Path) -> bool:
    """True when *path* holds a git checkout (``.git`` dir or worktree file)."""
    return (path / ".git").exists()


def _resolve_root(
    repository: str, repo_path: str | None, context: McpToolContext | None
) -> Path | None:
    """Resolve *repository* to a git checkout, or ``None`` when unresolved."""
    candidates: list[str] = []
    if repo_path:
        candidates.append(repo_path)
    candidates.append(repository)
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if _is_checkout(path):
            return path.resolve()
    if context is not None:
        try:
            resolved = context.resolve_repo_dir(context.get_git_instance(), repository)
        except Exception:
            resolved = None
        if resolved and _is_checkout(Path(str(resolved))):
            return Path(str(resolved)).resolve()
    return None
