"""RM-IDENTITY-R009: the merge queue's coordinated pause.

While a history rewrite is in flight the queue must hold: a queued candidate's
base is about to stop existing, so neither admission (:func:`enqueue`) nor a
drain (:func:`run_queue`) may act on the pre-rewrite history. ``pause`` and
``resume`` are the two explicit queue operations the rewrite half of the
identity row calls through ``merge_queue.dispatch``; this module proves the
queue-side contract they rely on. The planned end-to-end coordination test
(``tests/test_history_identity_coordination.py``) lands with the rewrite row
that drives these operations.
"""

from __future__ import annotations

import os
import subprocess
import textwrap
from collections.abc import Iterator
from pathlib import Path

import pytest

from repository_manager import merge_queue as mq
from repository_manager.governance import lanes
from repository_manager.lane_registry import FakeDurableLaneAuthority, LaneRegistry
from tests.portable_paths import SHELL, sh_arg
from tests.test_merge_queue import FakeGit

pytestmark = pytest.mark.spec("RM-IDENTITY-R009")

_GATE_CONFIG = """
schema_version: 2
base: main
batch_size: 8
gates:
  - name: always-green
    command: ["./gate.sh"]
    stage: integration
    timeout: 60
    compare: lines
"""


def _run(cmd: str, cwd: Path) -> str:
    proc = subprocess.run(
        sh_arg(cmd),
        shell=SHELL,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


_REGISTRY: LaneRegistry | None = None


@pytest.fixture(autouse=True)
def _authorized_test_lane_registry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[LaneRegistry]:
    """Authorize every throwaway checkout, exactly as test_merge_queue does."""
    global _REGISTRY
    lanes_root = (tmp_path / "lanes").resolve()
    monkeypatch.setattr(lanes, "_configured_lane_temp_root", lambda: lanes_root)
    registry = LaneRegistry(":memory:", authority=FakeDurableLaneAuthority())
    monkeypatch.setattr(mq, "_default_lane_registry", lambda: registry)
    _REGISTRY = registry
    try:
        yield registry
    finally:
        _REGISTRY = None


def _init_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _run("git init -q -b main", root)
    _run("git config user.email t@t.io && git config user.name t", root)
    _run("git config commit.gpgsign false", root)
    assert _REGISTRY is not None
    _REGISTRY.allocate(
        root,
        "main",
        root,
        owner_id="test-owner",
        session_id="test-session",
        idempotency_key=f"authorize:{root}",
    )
    (root / "gate.sh").write_text("#!/bin/sh\nexit 0\n")
    os.chmod(root / "gate.sh", 0o755)
    (root / mq.CONFIG_FILENAME).write_text(textwrap.dedent(_GATE_CONFIG))
    (root / "ok.txt").write_text("fine\n")
    _run("git add -A", root)
    _run('git commit -q -m "init"', root)
    return root


def _candidate(repo: Path, branch: str) -> None:
    _run(f"git checkout -q -b {branch} main", repo)
    (repo / "feature.txt").write_text("new work\n")
    _run("git add -A", repo)
    _run(f'git commit -q -m "{branch}"', repo)
    _run("git checkout -q main", repo)


def test_pause_holds_admission_and_the_drain(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "paused")
    _candidate(repo, "feat/x")
    _candidate(repo, "feat/y")
    head = _run("git rev-parse main", repo)

    assert mq.enqueue("feat/x", path=repo)["enqueued"] is True

    paused = mq.pause_queue("history rewrite in flight", path=repo)
    assert paused["ok"] is True
    assert paused["paused"] is True
    assert paused["reason"] == "history rewrite in flight"

    # Admission refuses: a new candidate must not join a queue whose base is
    # about to be rewritten.
    with pytest.raises(mq.MergeQueueError, match="paused"):
        mq.enqueue("feat/y", path=repo)

    # The drain refuses too -- and the queued candidate stays queued, never
    # merged against the stale history.
    with pytest.raises(mq.MergeQueueError, match="paused"):
        mq.run_queue(
            path=repo,
            git=FakeGit(str(repo.parent), {"paused": str(repo)}),
            prune=False,
        )
    assert _run("git rev-parse main", repo) == head

    report = mq.queue_report(path=repo)
    assert report["paused"]["paused"] is True
    assert report["paused"]["reason"] == "history rewrite in flight"
    assert report["depth"] == 1


def test_pause_is_visible_from_every_checkout(tmp_path: Path) -> None:
    """The hold is per-repository state, shared by every working tree."""
    repo = _init_repo(tmp_path / "shared")
    worktree = tmp_path / "shared-wt"
    _run(f"git worktree add -q --detach {worktree} main", repo)

    mq.pause_queue("rewrite", path=repo)
    assert mq.queue_state(path=worktree)["paused"] is True

    mq.resume_queue(path=worktree)
    assert mq.queue_state(path=repo)["paused"] is False


def test_resume_returns_admission_and_the_drain_lands(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "resume")
    _candidate(repo, "feat/x")
    mq.pause_queue("rewrite", path=repo)

    resumed = mq.resume_queue(path=repo)
    assert resumed["ok"] is True
    assert resumed["paused"] is False

    assert mq.enqueue("feat/x", path=repo)["enqueued"] is True
    result = mq.run_queue(
        path=repo,
        git=FakeGit(str(repo.parent), {"resume": str(repo)}),
        prune=False,
    )
    assert result["drained"] == 1
    assert result["landed"] == 1


def test_dispatch_serves_pause_and_resume(tmp_path: Path) -> None:
    """The CLI and the MCP tool share one core: both verbs are dispatch rows."""
    repo = _init_repo(tmp_path / "dispatch")

    out = mq.dispatch("pause", path=repo, reason="rewrite in flight")
    assert out["ok"] is True
    assert out["paused"] is True
    assert out["reason"] == "rewrite in flight"

    out = mq.dispatch("resume", path=repo)
    assert out["ok"] is True
    assert out["paused"] is False
