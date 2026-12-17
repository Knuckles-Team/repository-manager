"""RM-GOVERNANCE-R040.2: version control tools for a workspace checkout."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from repository_manager.workspace_checkout import (
    AllocateRequest,
    WorkspaceCheckouts,
)
from repository_manager.workspace_refusal import WorkspaceRefusal
from repository_manager.workspace_vcs import WorkspaceVcs
from tests import workspace_fixtures as fx

pytestmark = pytest.mark.spec("RM-GOVERNANCE-R040.2")

BODY = "".join(f"line {n}\n" for n in range(1, 31))


class Queue:
    """A recorded merge queue."""

    def __init__(self) -> None:
        self.offered: list[dict[str, Any]] = []

    def __call__(self, branch: str, **kwargs: Any) -> dict[str, Any]:
        self.offered.append({"branch": branch, **kwargs})
        return {"enqueued": True, "id": branch}


def _code(call) -> str:
    try:
        call()
    except WorkspaceRefusal as refusal:
        return refusal.code
    raise AssertionError("the call must refuse")


@pytest.fixture
def checkouts(tmp_path: Path) -> WorkspaceCheckouts:
    return fx.make_service(
        tmp_path, fx.make_repository(tmp_path, {"a.txt": BODY, "b.txt": "b\n"})
    )


@pytest.fixture
def lease(checkouts: WorkspaceCheckouts) -> dict[str, Any]:
    request = AllocateRequest(
        "acme", "alice", "proj", "feat/x", "main", "local", 600, "k"
    )
    return checkouts.allocate(request)


def _edit_two_regions(lease: dict[str, Any]) -> None:
    path = Path(lease["path"]) / "a.txt"
    lines = path.read_text().splitlines(keepends=True)
    lines[2] = "changed three\n"
    lines[25] = "changed twenty-six\n"
    path.write_text("".join(lines))


def _ids(status: dict[str, Any], path: str = "a.txt") -> list[dict[str, Any]]:
    (entry,) = [f for f in status["files"] if f["path"] == path]
    return entry["hunks"]


def test_stage_hunk_commit_reviewed_paths_and_queue_push(
    checkouts: WorkspaceCheckouts, lease: dict[str, Any]
) -> None:
    queue = Queue()
    vcs = WorkspaceVcs(checkouts, enqueue=queue)
    who = (lease["checkout_id"], lease["fence_token"])
    _edit_two_regions(lease)

    first, second = _ids(vcs.status(*who))
    assert not first["staged"] and not second["staged"]
    # staging one hunk keeps the other id, and a repeat changes nothing
    after = vcs.stage_hunks(*who, hunk_ids=[first["id"]])
    assert [h["id"] for h in _ids(after)] == [first["id"], second["id"]]
    assert [h["staged"] for h in _ids(after)] == [True, False]
    assert vcs.stage_hunks(*who, hunk_ids=[first["id"]]) == after
    cached = fx.git("diff --cached -U0", lease["path"])
    assert "changed three" in cached and "twenty-six" not in cached
    # unstaging the hunk returns it to the working tree
    undone = vcs.unstage_hunks(*who, hunk_ids=[first["id"]])
    assert [h["staged"] for h in _ids(undone)] == [False, False]
    assert _code(lambda: vcs.stage_hunks(*who, hunk_ids=["f" * 64])) == "HUNK_STALE"

    # a path outside the reviewed list refuses and commits nothing
    vcs.stage_hunks(*who, paths=["a.txt"])
    (Path(lease["path"]) / "b.txt").write_text("b2\n")
    vcs.stage_hunks(*who, paths=["b.txt"])
    head = fx.git("rev-parse HEAD", lease["path"])
    assert _code(lambda: vcs.commit(*who, ["a.txt"], "edit a")) == "PATH_NOT_REVIEWED"
    assert fx.git("rev-parse HEAD", lease["path"]) == head

    done = vcs.commit(*who, ["a.txt", "b.txt"], "edit a and b")
    assert done["commit"] == fx.git("rev-parse HEAD", lease["path"])
    assert done["tree"] == fx.git("rev-parse HEAD^{tree}", lease["path"])

    pushed = vcs.push(*who)
    assert pushed == {"candidate": "feat/x", "queued": True}
    assert queue.offered[0]["branch"] == "feat/x" and queue.offered[0]["base"] == "main"


def test_a_red_gate_commits_nothing_and_a_wrong_fence_is_forbidden(
    checkouts: WorkspaceCheckouts, lease: dict[str, Any]
) -> None:
    vcs = WorkspaceVcs(checkouts, gate=["false"], enqueue=Queue())
    who = (lease["checkout_id"], lease["fence_token"])
    _edit_two_regions(lease)
    head = fx.git("rev-parse HEAD", lease["path"])
    assert _code(lambda: vcs.commit(*who, ["a.txt"], "red")) == "VCS_GATES_FAILED"
    assert fx.git("rev-parse HEAD", lease["path"]) == head
    assert (
        _code(lambda: vcs.status(lease["checkout_id"], "wrong"))
        == "WORKSPACE_FORBIDDEN"
    )
    assert (
        _code(lambda: vcs.status("missing", lease["fence_token"]))
        == "WORKSPACE_NOT_FOUND"
    )


def test_branch_switch_and_conflicted_paths(
    checkouts: WorkspaceCheckouts, lease: dict[str, Any]
) -> None:
    vcs = WorkspaceVcs(checkouts, enqueue=Queue())
    who = (lease["checkout_id"], lease["fence_token"])
    assert vcs.branch(*who, "side") == {"branch": "side"}
    _edit_two_regions(lease)
    assert _code(lambda: vcs.switch(*who, "side")) == "WORKSPACE_STATE_ILLEGAL"
    (Path(lease["path"]) / "c.txt").write_text(
        "<<<<<<< ours\nx\n=======\ny\n>>>>>>> theirs\n"
    )
    assert (
        _code(lambda: vcs.stage_hunks(*who, paths=["c.txt"]))
        == "WORKSPACE_STATE_ILLEGAL"
    )
    fx.git("checkout -- a.txt", lease["path"])
    assert vcs.switch(*who, "side") == {"branch": "side"}
