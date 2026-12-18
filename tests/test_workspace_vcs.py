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
    vcs = fx.make_vcs(checkouts, enqueue=queue)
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
    assert (
        _code(lambda: fx.commit(vcs, who, ["a.txt"], "edit a")) == "PATH_NOT_REVIEWED"
    )
    assert fx.git("rev-parse HEAD", lease["path"]) == head

    done = fx.commit(vcs, who, ["a.txt", "b.txt"], "edit a and b")
    assert done["commit"] == fx.git("rev-parse HEAD", lease["path"])
    assert done["tree"] == fx.git("rev-parse HEAD^{tree}", lease["path"])

    pushed = fx.push(vcs, who)
    assert pushed == {"candidate": "feat/x", "queued": True}
    assert queue.offered[0]["branch"] == "feat/x" and queue.offered[0]["base"] == "main"


def test_a_red_gate_commits_nothing_and_a_wrong_fence_is_forbidden(
    checkouts: WorkspaceCheckouts, lease: dict[str, Any]
) -> None:
    vcs = fx.make_vcs(checkouts, gate=["false"], enqueue=Queue())
    who = (lease["checkout_id"], lease["fence_token"])
    _edit_two_regions(lease)
    head = fx.git("rev-parse HEAD", lease["path"])
    assert _code(lambda: fx.commit(vcs, who, ["a.txt"], "red")) == "VCS_GATES_FAILED"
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
    vcs = fx.make_vcs(checkouts, enqueue=Queue())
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


# spec: RM-GOVERNANCE-R041.5
def test_commit_and_push_need_an_approval_bound_to_the_reviewed_digest(
    checkouts: WorkspaceCheckouts, lease: dict[str, Any]
) -> None:
    queue = Queue()
    verifier = fx.Verifier()
    vcs = fx.make_vcs(checkouts, enqueue=queue, redeem=verifier)
    who = (lease["checkout_id"], lease["fence_token"])
    _edit_two_regions(lease)
    vcs.stage_hunks(*who, paths=["a.txt"])
    digest = vcs.status(*who)["changeset_digest"]
    head = fx.git("rev-parse HEAD", lease["path"])

    # no approval, a proof for another tool, and a digest that is not the staged one all refuse
    assert (
        _code(lambda: vcs.commit(*who, ["a.txt"], "m", None, "", digest))
        == "GIT_WRITE_NOT_APPROVED"
    )
    assert (
        _code(
            lambda: vcs.commit(
                *who, ["a.txt"], "m", None, fx.approval("rm_workspace_vcs_push"), digest
            )
        )
        == "GIT_WRITE_NOT_APPROVED"
    )
    assert (
        _code(
            lambda: vcs.commit(
                *who, ["a.txt"], "m", None, fx.approval("rm_workspace_vcs_commit"), ""
            )
        )
        == "GIT_WRITE_DIGEST_MISMATCH"
    )
    assert (
        _code(
            lambda: vcs.commit(
                *who,
                ["a.txt"],
                "m",
                None,
                fx.approval("rm_workspace_vcs_commit"),
                "0" * 64,
            )
        )
        == "GIT_WRITE_DIGEST_MISMATCH"
    )
    assert fx.git("rev-parse HEAD", lease["path"]) == head

    proof = fx.approval("rm_workspace_vcs_commit")
    done = vcs.commit(*who, ["a.txt"], "edit", None, proof, digest)
    assert done["commit"] == fx.git("rev-parse HEAD", lease["path"])
    # the proof is spent once
    assert (
        _code(lambda: vcs.commit(*who, ["a.txt"], "again", None, proof, digest))
        == "GIT_WRITE_NOT_APPROVED"
    )

    head_digest = vcs.status(*who)["head_digest"]
    assert (
        _code(
            lambda: vcs.push(
                *who, "", None, fx.approval("rm_workspace_vcs_push"), "1" * 64
            )
        )
        == "GIT_WRITE_DIGEST_MISMATCH"
    )
    assert queue.offered == []
    pushed = vcs.push(*who, "", None, fx.approval("rm_workspace_vcs_push"), head_digest)
    assert pushed["queued"] is True and len(queue.offered) == 1
    written = [
        r for r in vcs.ledger_for(None)._db.execute("select state from git_write")
    ]
    assert sorted(r[0] for r in written).count("written") == 2


# spec: RM-GOVERNANCE-R041.5
def test_status_and_the_other_actions_need_no_proof_and_only_commit_and_push_redeem(
    checkouts: WorkspaceCheckouts, lease: dict[str, Any]
) -> None:
    verifier = fx.Verifier()
    calls: list[str] = []

    async def counting(reference, **call):
        calls.append(call["tool"])
        await verifier(reference, **call)

    vcs = fx.make_vcs(checkouts, enqueue=Queue(), redeem=counting)
    who = (lease["checkout_id"], lease["fence_token"])
    _edit_two_regions(lease)
    vcs.status(*who)
    vcs.stage_hunks(*who, paths=["a.txt"])
    vcs.unstage_hunks(*who, paths=["a.txt"])
    vcs.branch(*who, "feat/side")
    assert calls == []
    vcs.stage_hunks(*who, paths=["a.txt"])
    fx.commit(vcs, who, ["a.txt"], "edit")
    assert calls == ["rm_workspace_vcs_commit"]
