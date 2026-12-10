"""RM-IDENTITY-R009: coordination between a rewrite in flight and the queue.

The rewrite half of the identity row (the planned ``run_rewrite``) pauses the
merge queue while it republishes history and resumes it only after the
remotes and CI have verified the new history. The rewrite caller does not
exist yet, so this module proves the queue-side contract that coordination
depends on: while the queue is paused, NO queued candidate merges against
the stale history -- and once the rewrite resumes, the same candidate lands
through the normal drain.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from repository_manager import merge_queue as mq
from tests.test_merge_queue import FakeGit

# The autouse lane-registry fixture lives with the pause tests; importing it
# scopes it to this module (a plugin registration would apply it to every test
# in the worker).
from tests.test_merge_queue_pause import (
    _authorized_test_lane_registry,
    _candidate,
    _init_repo,
    _run,
)

__all__ = ["_authorized_test_lane_registry"]

pytestmark = pytest.mark.spec("RM-IDENTITY-R009")


def test_no_queued_candidate_merges_against_stale_history(
    tmp_path: Path,
) -> None:
    repo = _init_repo(tmp_path / "coordination")
    _candidate(repo, "feat/rewrite-base")
    head = _run("git rev-parse main", repo)

    assert mq.enqueue("feat/rewrite-base", path=repo)["enqueued"] is True

    # A rewrite is in flight: the queue is paused over the candidate.
    mq.pause_queue("identity rewrite in flight", path=repo)

    # The drain refuses -- the queued candidate is not merged against the
    # pre-rewrite history, and the base does not move.
    with pytest.raises(mq.MergeQueueError, match="paused"):
        mq.run_queue(
            path=repo,
            git=FakeGit(str(repo.parent), {"coordination": str(repo)}),
            prune=False,
        )
    assert _run("git rev-parse main", repo) == head
    assert mq.queue_report(path=repo)["depth"] == 1

    # The rewrite verifies the new history and resumes; the very same
    # candidate now lands through the normal drain.
    mq.resume_queue(path=repo)
    result = mq.run_queue(
        path=repo,
        git=FakeGit(str(repo.parent), {"coordination": str(repo)}),
        prune=False,
    )
    assert result["drained"] == 1
    assert result["landed"] == 1
    assert mq.queue_report(path=repo)["depth"] == 0
