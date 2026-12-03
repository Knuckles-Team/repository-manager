"""RM-SCM-R002: export landed changesets to git mirrors and pull commits back.

The commit to export is fetched from the git bridge of the engine and pushed
to each mirror with a plain ``git push`` (never forced). A mirror whose tip is
not an ancestor of the commit refuses with ``MIRROR_DIVERGED`` before any push.
A commit made on a mirror comes back through :func:`import_history`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from scion_sdk.source.client import SourceClient

from repository_manager.history_identity.discovery import GitCommandError, GitRunner
from repository_manager.source_changesets.importer import import_history
from repository_manager.source_changesets.models import (
    ImportPlan,
    ImportReceipt,
    MirrorReceipt,
    MirrorRefusal,
    MirrorTarget,
    SourceChangesetRefused,
)

FORBIDDEN_PUSH_FLAGS = ("--force", "--force-with-lease", "-f")


def _remote_tip(repo: Path, runner: GitRunner, target: MirrorTarget) -> str:
    out = runner.run(repo, ("ls-remote", target.remote, f"refs/heads/{target.branch}"))
    return out.split()[0] if out.split() else ""


def _check_not_diverged(
    repo: Path, runner: GitRunner, target: MirrorTarget, commit_sha: str
) -> None:
    tip = _remote_tip(repo, runner, target)
    if not tip or tip == commit_sha:
        return
    try:
        runner.run(repo, ("merge-base", "--is-ancestor", tip, commit_sha))
    except GitCommandError as exc:
        raise SourceChangesetRefused(
            MirrorRefusal.MIRROR_DIVERGED,
            f"{target.host}/{target.branch} tip {tip} is not an ancestor of {commit_sha}",
        ) from exc


def mirror_changeset(
    *,
    repo_path: Path,
    runner: GitRunner,
    bridge_remote: str,
    bridge_ref: str,
    changeset_id: str,
    targets: Sequence[MirrorTarget],
) -> list[MirrorReceipt]:
    """Fetch the landed commit from the bridge and push it to every target.

    Every target is checked for divergence before the first push, so a
    refusal leaves every mirror untouched. ``changeset_id`` is the tree id of
    the landed changeset and must equal the fetched commit's tree.
    """
    runner.run(repo_path, ("fetch", "--no-tags", bridge_remote, bridge_ref))
    commit_sha = runner.run(repo_path, ("rev-parse", "FETCH_HEAD")).strip()
    tree_hash = runner.run(repo_path, ("rev-parse", f"{commit_sha}^{{tree}}")).strip()
    if tree_hash != changeset_id:
        raise SourceChangesetRefused(
            MirrorRefusal.MIRROR_TREE_MISMATCH,
            f"bridge commit tree {tree_hash} != changeset {changeset_id}",
        )
    for target in targets:
        _check_not_diverged(repo_path, runner, target, commit_sha)
    receipts: list[MirrorReceipt] = []
    for target in targets:
        runner.run(
            repo_path,
            ("push", target.remote, f"{commit_sha}:refs/heads/{target.branch}"),
        )
        receipts.append(
            MirrorReceipt(
                changeset_id=changeset_id,
                commit_sha=commit_sha,
                tree_hash=tree_hash,
                host=target.host,
            )
        )
    return receipts


async def pull_back(
    target: MirrorTarget,
    *,
    client: SourceClient,
    repo_path: Path,
    runner: GitRunner,
) -> ImportReceipt:
    """Import the commits a mirror holds that the engine does not yet."""
    runner.run(repo_path, ("fetch", "--no-tags", target.remote, target.branch))
    return await import_history(
        ImportPlan(repo=target.repo, remote=target.remote, refs=("FETCH_HEAD",)),
        client=client,
        repo_path=repo_path,
        runner=runner,
    )
