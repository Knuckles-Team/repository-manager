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

from repository_manager.history_identity.discovery import GitRunner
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


def _list_commits(repo: Path, runner: GitRunner, plan: ImportPlan) -> list[_Commit]:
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
    shas = [c.sha for c in commits]
    start = shas.index(plan.first_commit) if plan.first_commit in shas else 0
    end = shas.index(plan.last_commit) + 1 if plan.last_commit in shas else len(shas)
    return commits[start:end]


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


def _changes(repo: Path, runner: GitRunner, commit: _Commit) -> tuple[ChangeEntry, ...]:
    args = ("diff-tree", "-r", "--no-renames", "--raw", "-z", "--root")
    parent = commit.parents[:1]
    raw = runner.run(repo, (*args, *parent, commit.sha))
    fields = raw.split("\x00")
    if parent == () and fields and fields[0] == commit.sha:
        fields = fields[1:]
    entries: list[ChangeEntry] = []
    index = 0
    while index + 1 < len(fields) and fields[index].startswith(":"):
        meta, path = fields[index].split(), fields[index + 1]
        index += 2
        status, new_sha = meta[4], meta[3]
        if status.startswith("D"):
            entries.append(ChangeEntry(path=path, operation="delete"))
            continue
        if meta[1] == "160000":  # submodule pointer: not file content
            continue
        blob = runner.run_bytes(repo, ("cat-file", "blob", new_sha))
        entries.append(
            ChangeEntry(
                path=path,
                operation="put",
                content_base64=base64.b64encode(blob).decode("ascii"),
            )
        )
    return tuple(entries)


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
    commits = _list_commits(repo_path, runner, plan)
    known = await _imported_commits(client, plan)
    branch = _branch_name(plan.refs[0])
    matches: list[bool] = []
    for commit in commits:
        if commit.sha in known:
            continue
        changes = _changes(repo_path, runner, commit)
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
                    runner.run(
                        repo_path, ("rev-parse", f"{commit.parents[0]}^{{tree}}")
                    ).strip()
                    if commit.parents
                    else "root"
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
                f"commit {commit.sha}: changeset tree {receipt.revision} != {commit.tree}",
            )
    return ImportReceipt(
        repo=plan.repo,
        first_commit=commits[0].sha if commits else None,
        last_commit=commits[-1].sha if commits else None,
        commits=len(matches),
        changesets=len(matches),
        tree_hash_matches=tuple(matches),
    )
