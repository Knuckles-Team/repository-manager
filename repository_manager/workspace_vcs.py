"""Version control tools for a workspace checkout (RM-GOVERNANCE-R040.2).

Reads the diff of one checkout, stages and unstages single hunks, commits reviewed paths
through ``safe_commit`` and promotes through ``merge_queue.enqueue``. There is no second
commit path, no second queue and no ``git push``. Every action needs the lane fence token
that ``rm_workspace_checkout`` returned.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scion_sdk.config import setting

from repository_manager import merge_queue, safe_commit
from repository_manager.git_write import GitWriteLedger, Redeemer, changeset_digest
from repository_manager.lane_record import LaneRecord
from repository_manager.workspace_checkout import WorkspaceCheckouts
from repository_manager.workspace_refusal import (
    GIT_WRITE_DIGEST_MISMATCH,
    GIT_WRITE_NOT_APPROVED,
    WORKSPACE_STATE_ILLEGAL,
    WorkspaceRefusal,
)

HUNK_STALE = "HUNK_STALE"
VCS_GATES_FAILED = "VCS_GATES_FAILED"
PATH_NOT_REVIEWED = "PATH_NOT_REVIEWED"

#: The git executable resolved through PATH once, so no call names a partial path.
_GIT = shutil.which("git") or "git"
_CANONICAL = json.JSONEncoder(
    sort_keys=True, separators=(",", ":"), ensure_ascii=False
).encode
_MARKER = re.compile(r"^(<{7}|={7}|>{7})(\s|$)", re.MULTILINE)
Gate = Sequence[str] | Callable[[Path], Any] | None


@dataclass
class Hunk:
    """One zero-context hunk of one file."""

    header: str
    old_lines: list[str]
    new_lines: list[str]
    raw: list[str]


@dataclass
class FileDiff:
    """The diff of one path: its patch header lines and its hunks."""

    path: str
    head: list[str] = field(default_factory=list)
    hunks: list[Hunk] = field(default_factory=list)


class _Parser:
    """The state of one ``git diff -U0`` parse; each line kind has one handler."""

    def __init__(self) -> None:
        self.files: dict[str, FileDiff] = {}
        self.current: FileDiff | None = None
        self.hunk: Hunk | None = None
        self.handlers = {
            "-": self._removed,
            "+": self._added,
            "@": self._hunk_header,
            "d": self._file_header,
        }

    def feed(self, line: str) -> None:
        self.handlers.get(line[:1], self._other)(line)

    def _removed(self, line: str) -> None:
        if self.hunk is None:
            return self._other(line)
        self.hunk.old_lines.append(line[1:])
        self.hunk.raw.append(line)

    def _added(self, line: str) -> None:
        if self.hunk is None:
            return self._other(line)
        self.hunk.new_lines.append(line[1:])
        self.hunk.raw.append(line)

    def _hunk_header(self, line: str) -> None:
        if self.current is None or not line.startswith("@@ "):
            return self._other(line)
        self.hunk = Hunk(line, [], [], [line])
        self.current.hunks.append(self.hunk)

    def _file_header(self, line: str) -> None:
        if not line.startswith("diff --git "):
            return self._other(line)
        path = line.rsplit(" b/", 1)[-1]
        self.hunk = None
        self.current = self.files.setdefault(path, FileDiff(path))
        self.current.head = [line]

    def _other(self, line: str) -> None:
        if self.current is not None:
            (self.hunk.raw if self.hunk is not None else self.current.head).append(line)


def parse_diff(text: str) -> dict[str, FileDiff]:
    """Parse ``git diff -U0`` output into one :class:`FileDiff` per path."""
    parser = _Parser()
    for line in text.split("\n"):
        parser.feed(line)
    return parser.files


def hunk_id(path: str, hunk: Hunk, ordinal: int) -> str:
    """SHA-256 of the canonical ``{path, old_lines, new_lines, ordinal}``."""
    canonical = _CANONICAL(
        {
            "path": path,
            "old_lines": hunk.old_lines,
            "new_lines": hunk.new_lines,
            "ordinal": ordinal,
        }
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _key(hunk: Hunk) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return tuple(hunk.old_lines), tuple(hunk.new_lines)


@dataclass
class Located:
    """One hunk with its stable id, its state and its patch hunk in the matching diff."""

    id: str
    path: str
    staged: bool
    hunk: Hunk
    patch: Hunk


def locate(
    everything: dict[str, FileDiff],
    unstaged: dict[str, FileDiff],
    staged: dict[str, FileDiff],
) -> list[Located]:
    """Give each hunk against HEAD its id and its patch hunk in the index or work diff.

    The ordinal is the position among the hunks of the path against HEAD, so the id does
    not change when other hunks are staged. Identical hunks of one path are matched in
    order: the first ones are the staged ones.
    """
    located: list[Located] = []
    for path, diff in everything.items():
        in_index = list(staged[path].hunks) if path in staged else []
        in_work = list(unstaged[path].hunks) if path in unstaged else []
        for ordinal, hunk in enumerate(diff.hunks):
            patch = _take(in_index, hunk)
            is_staged = patch is not None
            patch = patch or _take(in_work, hunk) or hunk
            located.append(
                Located(hunk_id(path, hunk, ordinal), path, is_staged, hunk, patch)
            )
    return located


def _take(pool: list[Hunk], wanted: Hunk) -> Hunk | None:
    for index, candidate in enumerate(pool):
        if _key(candidate) == _key(wanted):
            return pool.pop(index)
    return None


def _git(
    tree: str, *args: str, data: str | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_GIT, *args],
        cwd=tree,
        input=data,
        capture_output=True,
        text=True,
        check=False,
    )


def _diff_texts(tree: str) -> tuple[str, str]:
    """The index diff and the whole diff against HEAD, read at the same time."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        staged = pool.submit(_git, tree, "diff", "--cached", "-U0")
        whole = pool.submit(_git, tree, "diff", "-U0", "HEAD")
        return _must(staged.result(), "diff"), _must(whole.result(), "diff")


def _must(done: subprocess.CompletedProcess[str], what: str) -> str:
    if done.returncode != 0:
        raise WorkspaceRefusal(WORKSPACE_STATE_ILLEGAL, f"{what} failed")
    return done.stdout


class WorkspaceVcs:
    """Version control of one leased checkout, fenced by its lane token."""

    def __init__(
        self,
        checkouts: WorkspaceCheckouts,
        *,
        gate: Gate = None,
        enqueue: Callable[..., dict[str, Any]] | None = None,
        ledger: GitWriteLedger | None = None,
        redeem: Redeemer | None = None,
        caller: Callable[[], str] | None = None,
    ) -> None:
        self.checkouts = checkouts
        self.gate = gate
        self._enqueue = enqueue or merge_queue.enqueue
        self._ledger = ledger
        self._ledgers: dict[str, GitWriteLedger] = {}
        self._redeem = redeem
        self._caller = caller or _sdk_caller

    def ledger_for(self, tenant: str | None) -> GitWriteLedger:
        """The git write ledger of a tenant: one SQLite file under the data directory, reloaded at start."""
        if self._ledger is not None:
            return self._ledger
        key = tenant or ""
        if key not in self._ledgers:
            directory = str(
                setting(
                    "WORKSPACE_GIT_WRITE_DIR",
                    os.path.join(self.checkouts.settings.tenant_root, ".git-writes"),
                )
            )
            self._ledgers[key] = GitWriteLedger.for_tenant(directory, key)
        return self._ledgers[key]

    def _approved_write(
        self,
        tool: str,
        record: LaneRecord,
        fence_token: str,
        tenant: str | None,
        arguments: dict[str, Any],
        approval_ref: str,
        claimed_digest: str,
        content_digest: str,
        action: Callable[[], Any],
    ) -> Any:
        """Run a git write as a reviewed and approved write (``RM-GOVERNANCE-R041.5``).

        The caller states the digest of the changeset it reviewed; the approval is a proof bound
        to this call, so it binds that digest. The write runs only when the content now at hand
        has the same digest, under a live lease.
        """
        if not approval_ref:
            raise WorkspaceRefusal(GIT_WRITE_NOT_APPROVED, "the write has no approval")
        if not claimed_digest:
            raise WorkspaceRefusal(
                GIT_WRITE_DIGEST_MISMATCH, "the call names no changeset digest"
            )
        ledger = self.ledger_for(tenant)
        write = ledger.draft(record.lane_id, record.owner_id or "")
        ledger.review(write.write_id, claimed_digest)
        try:
            ledger.approve_from_proof(
                write.write_id,
                approval_ref,
                tool=tool,
                arguments=arguments,
                caller=self._caller(),
                redeem=self._redeem,
            )
        except WorkspaceRefusal:
            ledger.refuse(write.write_id)
            raise
        return ledger.write(
            write.write_id,
            self.checkouts,
            fence_token,
            tenant,
            content_digest,
            action,
        )

    def _tree(
        self, checkout_id: str, fence_token: str, tenant: str | None
    ) -> tuple[LaneRecord, str]:
        record = self.checkouts._lane(checkout_id, fence_token, tenant)
        return record, record.worktree_path

    def _writable(
        self, checkout_id: str, fence_token: str, tenant: str | None
    ) -> tuple[LaneRecord, str]:
        """The checkout of a write: admitted only under a live lease (``RM-GOVERNANCE-R041.2``)."""
        record = self.checkouts.require_live(checkout_id, fence_token, tenant)
        return record, record.worktree_path

    # -- reads -------------------------------------------------------------------
    def _located(
        self, tree: str, texts: tuple[str, str] | None = None
    ) -> tuple[list[Located], dict[str, FileDiff], dict[str, FileDiff]]:
        in_index, whole = texts or _diff_texts(tree)
        everything = parse_diff(whole)
        if not in_index:
            # nothing is staged, so the work diff is the whole diff: one parse
            return locate(everything, everything, {}), everything, {}
        unstaged = parse_diff(_must(_git(tree, "diff", "-U0"), "diff"))
        staged = parse_diff(in_index)
        return locate(everything, unstaged, staged), unstaged, staged

    def status(
        self, checkout_id: str, fence_token: str, tenant: str | None = None
    ) -> dict[str, Any]:
        """Per-file hunks of the checkout, with their stable ids and staged state."""
        _, tree = self._tree(checkout_id, fence_token, tenant)
        return self._status_of(tree)

    def _status_of(self, tree: str) -> dict[str, Any]:
        located, _, _ = self._located(tree)
        files: dict[str, dict[str, Any]] = {}
        for item in located:
            entry = files.setdefault(item.path, {"path": item.path, "hunks": []})
            entry["hunks"].append(
                {
                    "id": item.id,
                    "header": item.hunk.header,
                    "lines": item.hunk.raw[1:],
                    "staged": item.staged,
                }
            )
        untracked = _must(
            _git(tree, "ls-files", "--others", "--exclude-standard", "-z"), "ls-files"
        )
        names = [n for n in untracked.split("\0") if n]
        for name in names:
            files.setdefault(name, {"path": name, "hunks": [], "untracked": True})
        return {
            "files": list(files.values()),
            "conflicts": [],
            "changeset_digest": _staged_digest(tree),
            "head_digest": _head_digest(tree),
        }

    # -- staging -----------------------------------------------------------------
    def stage_hunks(
        self,
        checkout_id: str,
        fence_token: str,
        hunk_ids: Sequence[str] = (),
        paths: Sequence[str] = (),
        tenant: str | None = None,
    ) -> dict[str, Any]:
        """Stage the named hunks, or whole ``paths``; a staged hunk changes nothing."""
        _, tree = self._writable(checkout_id, fence_token, tenant)
        if paths:
            self._stage_paths(tree, paths)
        if hunk_ids:
            self._apply(tree, hunk_ids, staging=True)
        return self._status_of(tree)

    def unstage_hunks(
        self,
        checkout_id: str,
        fence_token: str,
        hunk_ids: Sequence[str] = (),
        paths: Sequence[str] = (),
        tenant: str | None = None,
    ) -> dict[str, Any]:
        """Unstage the named hunks, or whole ``paths``."""
        _, tree = self._writable(checkout_id, fence_token, tenant)
        if paths:
            _must(_git(tree, "restore", "--staged", "--", *paths), "unstage")
        if hunk_ids:
            self._apply(tree, hunk_ids, staging=False)
        return self._status_of(tree)

    def _stage_paths(self, tree: str, paths: Sequence[str]) -> None:
        for path in paths:
            unmerged = _must(_git(tree, "ls-files", "-u", "--", path), "ls-files")
            if unmerged.strip() or _has_markers(Path(tree) / path):
                raise WorkspaceRefusal(
                    WORKSPACE_STATE_ILLEGAL, "a path still holds conflict regions"
                )
        _must(_git(tree, "add", "--", *paths), "stage")

    def _apply(self, tree: str, hunk_ids: Sequence[str], *, staging: bool) -> None:
        located, unstaged, staged = self._located(tree)
        chosen = _chosen(located, hunk_ids, staging=staging)
        if not chosen:
            return
        patch = _patch(chosen, unstaged if staging else staged)
        flags = ["apply", "--cached", "--unidiff-zero"] + ([] if staging else ["-R"])
        _must(_git(tree, *flags, "-", data=patch), "apply the hunks")

    # -- commit, branch, switch, push ----------------------------------------------
    def commit(
        self,
        checkout_id: str,
        fence_token: str,
        paths: Sequence[str],
        message: str,
        tenant: str | None = None,
        approval_ref: str = "",
        changeset_digest: str = "",
    ) -> dict[str, Any]:
        """Commit the reviewed ``paths`` as an approved write through ``safe_commit`` and its gate."""
        record, tree = self._writable(checkout_id, fence_token, tenant)
        return self._approved_write(
            "rm_workspace_vcs_commit",
            record,
            fence_token,
            tenant,
            {
                "checkout_id": checkout_id,
                "paths": list(paths),
                "message": message,
                "changeset_digest": changeset_digest,
            },
            approval_ref,
            changeset_digest,
            _staged_digest(tree),
            lambda: self._commit(tree, paths, message),
        )

    def _commit(self, tree: str, paths: Sequence[str], message: str) -> dict[str, Any]:
        staged = [
            n
            for n in _must(
                _git(tree, "diff", "--cached", "--name-only", "-z"), "diff"
            ).split("\0")
            if n
        ]
        outside = [n for n in staged if n not in set(paths)]
        if outside:
            raise WorkspaceRefusal(
                PATH_NOT_REVIEWED, f"{len(outside)} staged path(s) are not reviewed"
            )
        result = safe_commit.safe_commit(
            tree, message, paths=list(paths), gate=self.gate
        )
        if not result.get("ok"):
            code = (
                VCS_GATES_FAILED
                if result.get("gate_invoked")
                else WORKSPACE_STATE_ILLEGAL
            )
            raise WorkspaceRefusal(
                code, str(result.get("error") or "commit refused")[:200]
            )
        tree_id = _must(_git(tree, "rev-parse", "HEAD^{tree}"), "rev-parse").strip()
        return {
            "commit": result["commit_sha"],
            "tree": tree_id,
            "gate_identity": {
                "gate_stage": result["gate_stage"],
                "gate_invoked": result["gate_invoked"],
            },
        }

    def branch(
        self, checkout_id: str, fence_token: str, name: str, tenant: str | None = None
    ) -> dict[str, Any]:
        """Create a branch of the checkout from its base."""
        record, tree = self._writable(checkout_id, fence_token, tenant)
        _must(_git(tree, "branch", name, record.base_ref), "branch")
        return {"branch": name}

    def switch(
        self, checkout_id: str, fence_token: str, name: str, tenant: str | None = None
    ) -> dict[str, Any]:
        """Switch the checkout to a branch; a dirty checkout refuses."""
        _, tree = self._writable(checkout_id, fence_token, tenant)
        if _must(
            _git(tree, "status", "--porcelain", "--untracked-files=no"), "status"
        ).strip():
            raise WorkspaceRefusal(WORKSPACE_STATE_ILLEGAL, "the checkout is dirty")
        _must(_git(tree, "switch", name), "switch")
        return {"branch": name}

    def push(
        self,
        checkout_id: str,
        fence_token: str,
        name: str = "",
        tenant: str | None = None,
        approval_ref: str = "",
        changeset_digest: str = "",
    ) -> dict[str, Any]:
        """Offer the branch to the merge queue as an approved write; the queue promotes it."""
        record, tree = self._writable(checkout_id, fence_token, tenant)
        return self._approved_write(
            "rm_workspace_vcs_push",
            record,
            fence_token,
            tenant,
            {
                "checkout_id": checkout_id,
                "name": name,
                "changeset_digest": changeset_digest,
            },
            approval_ref,
            changeset_digest,
            _head_digest(tree),
            lambda: self._offer(record, tree, name),
        )

    def _offer(self, record: LaneRecord, tree: str, name: str) -> dict[str, Any]:
        branch = name or record.branch
        offered = self._enqueue(
            branch,
            base=record.base_ref,
            worktree=tree,
            path=tree,
            lane_registry=self.checkouts.registry,
        )
        return {"candidate": str(offered.get("id", branch)), "queued": True}


def _staged_digest(tree: str) -> str:
    """The digest of the staged changeset of a checkout."""
    return changeset_digest([_diff_texts(tree)[0]])


def _head_digest(tree: str) -> str:
    """The digest of the commit a push offers."""
    return changeset_digest(
        [_must(_git(tree, "rev-parse", "HEAD"), "rev-parse").strip()]
    )


def _sdk_caller() -> str:
    from scion_sdk.identity import current_actor

    return current_actor().actor_id


def _chosen(
    located: Sequence[Located], hunk_ids: Sequence[str], *, staging: bool
) -> list[Located]:
    """The hunks to change: every id must be current, and a hunk already there is skipped."""
    by_id = {item.id: item for item in located}
    missing = [h for h in hunk_ids if h not in by_id]
    if missing:
        raise WorkspaceRefusal(HUNK_STALE, f"{len(missing)} hunk id(s) are stale")
    wanted = [by_id[h] for h in dict.fromkeys(hunk_ids)]
    return [item for item in wanted if item.staged is not staging]


def _patch(chosen: Sequence[Located], diffs: dict[str, FileDiff]) -> str:
    """One patch holding the file header and the chosen hunks of each path."""
    by_path: dict[str, list[Hunk]] = {}
    for item in chosen:
        by_path.setdefault(item.path, []).append(item.patch)
    parts: list[str] = []
    for path, hunks in by_path.items():
        parts.extend(diffs[path].head)
        for hunk in hunks:
            parts.extend(hunk.raw)
    return "\n".join(parts) + "\n"


def _has_markers(path: Path) -> bool:
    try:
        return bool(_MARKER.search(path.read_text(errors="replace")))
    except OSError:
        return False
