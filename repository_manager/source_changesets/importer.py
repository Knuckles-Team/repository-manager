"""RM-SCM-R001: import one repository's git history as engine changesets.

Each commit becomes one changeset submitted through the SDK source client.
The already-imported set is read back from the client's ``history`` so no
second store exists; a re-run therefore submits only new commits.
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from pathlib import Path

from scion_sdk.source.client import (
    ChangeEntry,
    CommitRequest,
    HistoryRequest,
    SourceClient,
)

from repository_manager.history_identity.discovery import GitCommandError, GitRunner
from repository_manager.source_changesets.models import (
    ImportPlan,
    ImportReceipt,
    ImportRefusal,
    SourceChangesetRefused,
)

_FIELD = "\x1f"
_RECORD = "\x1e"
_COMMIT_TRAILER = re.compile(r"^Git-Commit: ([0-9a-f]{40})$", re.MULTILINE)
_TRAILER_LINE = re.compile(r"^[A-Za-z][A-Za-z0-9-]*: \S")

#: Commits per git batch. One ``diff-tree --stdin`` plus one ``cat-file
#: --batch`` serves a whole batch, so importing a full history costs a
#: handful of git subprocesses instead of roughly three per commit -- that
#: per-commit spawn storm is what let a loaded host blow any wall-clock
#: ceiling on the import. The batch also bounds resident changeset content:
#: only one batch's entries are held at a time.
_BATCH_COMMITS = 256


@dataclass(frozen=True)
class _Commit:
    sha: str
    tree: str
    parents: tuple[str, ...]
    author: str
    message: str


def _branch_name(ref: str) -> str:
    if ref == "HEAD":
        return "main"
    return ref.removeprefix("refs/heads/")


def _list_commits(
    repo: Path, runner: GitRunner, plan: ImportPlan
) -> tuple[list[_Commit], dict[str, str]]:
    """The commits to import, plus sha -> tree for the WHOLE listing.

    The tree map lets a commit's ``base_revision`` be its parent's tree with
    no extra git call: ``git log`` lists every ancestor, hence every parent
    (the slice below only narrows which commits get imported, never which
    trees the map carries).
    """
    raw = runner.run(
        repo,
        (
            "log",
            "--topo-order",
            "--reverse",
            f"--format=%H{_FIELD}%T{_FIELD}%P{_FIELD}%an <%ae>{_FIELD}%B{_RECORD}",
            *plan.refs,
        ),
    )
    commits: list[_Commit] = []
    for record in raw.split(_RECORD):
        if not record.strip():
            continue
        sha, tree, parents, author, message = record.lstrip("\n").split(_FIELD, 4)
        commits.append(
            _Commit(sha, tree, tuple(parents.split()), author, message.rstrip())
        )
    trees = {c.sha: c.tree for c in commits}
    shas = [c.sha for c in commits]
    start = shas.index(plan.first_commit) if plan.first_commit in shas else 0
    end = shas.index(plan.last_commit) + 1 if plan.last_commit in shas else len(shas)
    return commits[start:end], trees


def _message_with_provenance(commit: _Commit) -> str:
    """Keep the message and its trailers; add the commit identity as trailers."""
    added = [f"Git-Commit: {commit.sha}", f"Git-Author: {commit.author}"]
    paragraphs = commit.message.split("\n\n")
    last = paragraphs[-1].splitlines()
    if len(paragraphs) > 1 and last and all(_TRAILER_LINE.match(x) for x in last):
        return commit.message + "\n" + "\n".join(added)
    return commit.message + "\n\n" + "\n".join(added)


async def _imported_commits(client: SourceClient, plan: ImportPlan) -> set[str]:
    seen: set[str] = set()
    continuation: str | None = None
    while True:
        page = await client.history(
            HistoryRequest(
                repository_id=plan.repo,
                ref=plan.refs[0],
                page_size=1000,
                continuation=continuation,
            )
        )
        for entry in page.entries:
            seen.update(_COMMIT_TRAILER.findall(entry.summary))
        continuation = page.continuation
        if continuation is None:
            return seen


def _entry_identities(meta: str) -> tuple[str, str, str]:
    """``(status, new_mode, new_blob)`` from one ``--raw`` meta field.

    The field is ``:src_mode dst_mode src_blob dst_blob status``; the NUL
    format is what ``diff-tree --raw -z`` emits per changed file.
    """
    parts = meta.split()
    return parts[4], parts[1], parts[3]


def _raw_blocks(
    repo: Path, runner: GitRunner, commits: list[_Commit]
) -> list[list[tuple[str, str]]]:
    """One ``git diff-tree --stdin`` for *commits*, oldest first.

    Returns each commit's ``--raw -z`` entries as ``(meta, path)`` fields --
    the same fields a single-commit ``diff-tree --raw -z`` returns. Every
    block opens with the commit's own sha as a NUL-terminated field, so the
    blocks are located by exact sha match, never by counting.
    """
    raw = runner.run_input(
        repo,
        ("diff-tree", "--stdin", "-r", "--no-renames", "--raw", "-z", "--root"),
        "".join(f"{commit.sha}\n" for commit in commits),
    )
    fields = raw.split("\x00")
    blocks: list[list[tuple[str, str]]] = []
    index = 0
    for commit in commits:
        while index < len(fields) and fields[index] != commit.sha:
            index += 1
        if index >= len(fields):
            raise GitCommandError(
                f"git diff-tree --stdin produced no block for {commit.sha}"
            )
        index += 1  # the block's own sha field
        block: list[tuple[str, str]] = []
        while index + 1 < len(fields) and fields[index].startswith(":"):
            block.append((fields[index], fields[index + 1]))
            index += 2
        blocks.append(block)
    return blocks


def _blob_contents(repo: Path, runner: GitRunner, oids: list[str]) -> dict[str, bytes]:
    """One ``git cat-file --batch`` for every distinct blob OID.

    ``run_input_bytes`` keeps stdout raw, so binary content survives; a
    missing object raises exactly like the per-blob ``cat-file`` this
    replaces.
    """
    if not oids:
        return {}
    out = runner.run_input_bytes(
        repo, ("cat-file", "--batch"), "".join(f"{oid}\n" for oid in oids)
    )
    contents: dict[str, bytes] = {}
    position = 0
    for oid in oids:
        newline = out.find(b"\n", position)
        if newline < 0:
            raise GitCommandError(f"git cat-file --batch ended mid-header for {oid}")
        header = out[position:newline].split()
        position = newline + 1
        if len(header) == 2 and header[1] == b"missing":
            raise GitCommandError(f"git cat-file blob {oid} failed: missing object")
        if len(header) < 3 or header[0] != oid.encode("ascii") or header[1] != b"blob":
            raise GitCommandError(
                f"git cat-file --batch returned an unexpected header for {oid}"
            )
        size = int(header[2])
        contents[oid] = out[position : position + size]
        position += size + 1  # the batch format ends every object with a newline
    return contents


def _changesets(
    repo: Path, runner: GitRunner, commits: list[_Commit]
) -> dict[str, tuple[ChangeEntry, ...]]:
    """The changeset entries for one batch: one diff-tree, one cat-file."""
    blocks = _raw_blocks(repo, runner, commits)
    oids: dict[str, None] = {}
    for block in blocks:
        for meta, _path in block:
            status, new_mode, new_blob = _entry_identities(meta)
            if not status.startswith("D") and new_mode != "160000":
                oids.setdefault(new_blob, None)
    contents = _blob_contents(repo, runner, list(oids))
    entries: dict[str, tuple[ChangeEntry, ...]] = {}
    for commit, block in zip(commits, blocks, strict=True):
        changes: list[ChangeEntry] = []
        for meta, path in block:
            status, new_mode, new_blob = _entry_identities(meta)
            if status.startswith("D"):
                changes.append(ChangeEntry(path=path, operation="delete"))
                continue
            if new_mode == "160000":  # submodule pointer: not file content
                continue
            changes.append(
                ChangeEntry(
                    path=path,
                    operation="put",
                    content_base64=base64.b64encode(contents[new_blob]).decode("ascii"),
                )
            )
        entries[commit.sha] = tuple(changes)
    return entries


def _refuse_if_shallow(repo: Path, runner: GitRunner) -> None:
    if runner.run(repo, ("rev-parse", "--is-shallow-repository")).strip() == "true":
        raise SourceChangesetRefused(
            ImportRefusal.IMPORT_SHALLOW_HISTORY, f"{repo} is a shallow clone"
        )


async def import_history(
    plan: ImportPlan,
    *,
    client: SourceClient,
    repo_path: Path,
    runner: GitRunner,
) -> ImportReceipt:
    """Submit one changeset per not-yet-imported commit, oldest first."""
    _refuse_if_shallow(repo_path, runner)
    commits, trees = _list_commits(repo_path, runner, plan)
    known = await _imported_commits(client, plan)
    branch = _branch_name(plan.refs[0])
    pending = [commit for commit in commits if commit.sha not in known]
    matches: list[bool] = []
    for start in range(0, len(pending), _BATCH_COMMITS):
        batch = pending[start : start + _BATCH_COMMITS]
        entries = _changesets(repo_path, runner, batch)
        for commit in batch:
            changes = entries[commit.sha]
            if not changes:
                raise SourceChangesetRefused(
                    ImportRefusal.IMPORT_EMPTY_COMMIT,
                    f"commit {commit.sha} has no file change",
                )
            receipt = await client.commit(
                CommitRequest(
                    repository_id=plan.repo,
                    branch=branch,
                    base_revision=(
                        trees[commit.parents[0]] if commit.parents else "root"
                    ),
                    message=_message_with_provenance(commit),
                    changes=changes,
                    change_id=commit.sha,
                )
            )
            matched = receipt.revision == commit.tree
            matches.append(matched)
            if not matched:
                raise SourceChangesetRefused(
                    ImportRefusal.IMPORT_TREE_MISMATCH,
                    f"commit {commit.sha}: changeset tree "
                    f"{receipt.revision} != {commit.tree}",
                )
    return ImportReceipt(
        repo=plan.repo,
        first_commit=commits[0].sha if commits else None,
        last_commit=commits[-1].sha if commits else None,
        commits=len(matches),
        changesets=len(matches),
        tree_hash_matches=tuple(matches),
    )
