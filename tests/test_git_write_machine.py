"""The git write machine: a test per edge and per refused pair, the digest, the approver and the lease."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from repository_manager.git_write import (
    GIT_WRITE_EDGES,
    GitWriteEvent,
    GitWriteLedger,
    GitWriteState,
    changeset_digest,
    git_write_transition,
)
from repository_manager.workspace_checkout import AllocateRequest
from repository_manager.workspace_refusal import WorkspaceRefusal
from tests import workspace_fixtures as fx

pytestmark = pytest.mark.spec("RM-GOVERNANCE-R041.5")

S = GitWriteState
V = GitWriteEvent


@pytest.mark.parametrize(
    ("source", "event", "target"),
    [
        (S.DRAFTED, V.REVIEW, S.REVIEWED),
        (S.DRAFTED, V.REFUSE, S.REFUSED),
        (S.REVIEWED, V.APPROVE, S.APPROVED),
        (S.REVIEWED, V.REVISE, S.DRAFTED),
        (S.REVIEWED, V.REFUSE, S.REFUSED),
        (S.APPROVED, V.REVISE, S.DRAFTED),
        (S.APPROVED, V.WRITE, S.WRITTEN),
        (S.APPROVED, V.REFUSE, S.REFUSED),
        (S.APPROVED, V.FAIL, S.FAILED),
    ],
    ids=[
        "drafted_review",
        "drafted_refuse",
        "reviewed_approve",
        "reviewed_revise",
        "reviewed_refuse",
        "approved_revise",
        "approved_write",
        "approved_refuse",
        "approved_fail",
    ],
)
def test_git_write_edge(source, event, target):
    assert git_write_transition(source, event) is target


@pytest.mark.parametrize(
    ("source", "event"),
    [
        (S.DRAFTED, V.APPROVE),
        (S.DRAFTED, V.REVISE),
        (S.DRAFTED, V.WRITE),
        (S.DRAFTED, V.FAIL),
        (S.REVIEWED, V.REVIEW),
        (S.REVIEWED, V.WRITE),
        (S.REVIEWED, V.FAIL),
        (S.APPROVED, V.REVIEW),
        (S.APPROVED, V.APPROVE),
        (S.WRITTEN, V.REVIEW),
        (S.WRITTEN, V.APPROVE),
        (S.WRITTEN, V.REVISE),
        (S.WRITTEN, V.WRITE),
        (S.WRITTEN, V.REFUSE),
        (S.WRITTEN, V.FAIL),
        (S.REFUSED, V.REVIEW),
        (S.REFUSED, V.APPROVE),
        (S.REFUSED, V.REVISE),
        (S.REFUSED, V.WRITE),
        (S.REFUSED, V.REFUSE),
        (S.REFUSED, V.FAIL),
        (S.FAILED, V.REVIEW),
        (S.FAILED, V.APPROVE),
        (S.FAILED, V.REVISE),
        (S.FAILED, V.WRITE),
        (S.FAILED, V.REFUSE),
        (S.FAILED, V.FAIL),
    ],
    ids=[
        "drafted_approve",
        "drafted_revise",
        "drafted_write",
        "drafted_fail",
        "reviewed_review",
        "reviewed_write",
        "reviewed_fail",
        "approved_review",
        "approved_approve",
        "written_review",
        "written_approve",
        "written_revise",
        "written_write",
        "written_refuse",
        "written_fail",
        "refused_review",
        "refused_approve",
        "refused_revise",
        "refused_write",
        "refused_refuse",
        "refused_fail",
        "failed_review",
        "failed_approve",
        "failed_revise",
        "failed_write",
        "failed_refuse",
        "failed_fail",
    ],
)
def test_git_write_refusal_of_every_other_pair(source, event):
    with pytest.raises(WorkspaceRefusal) as refusal:
        git_write_transition(source, event)
    assert refusal.value.code == "GIT_WRITE_STATE_ILLEGAL"


def test_the_table_has_nine_edges_and_three_final_states():
    assert len(GIT_WRITE_EDGES) == 9
    assert not [pair for pair in GIT_WRITE_EDGES if pair[0] in (S.WRITTEN, S.REFUSED, S.FAILED)]


def _code(call) -> str:
    try:
        call()
    except WorkspaceRefusal as refusal:
        return refusal.code
    raise AssertionError("the call must refuse")


class _Clock:
    def __init__(self):
        from datetime import UTC, datetime

        self.now = datetime.now(UTC)

    def __call__(self):
        return self.now


def _approved(tmp_path: Path, ttl: int = 600):
    clock = _Clock()
    service = fx.make_service(tmp_path, fx.make_repository(tmp_path), clock=clock)
    lease = service.allocate(AllocateRequest("acme", "alice", "proj", "feat/x", "main", "local", ttl, "k"))
    ledger = GitWriteLedger()
    digest = changeset_digest(["@@ a", "@@ b"])
    write = ledger.draft(lease["checkout_id"], "alice")
    ledger.review(write.write_id, digest)
    approved = ledger.approve(write.write_id, "bob", digest)
    return clock, service, lease, ledger, approved, digest


def test_a_write_needs_the_approved_digest(tmp_path: Path):
    _, service, lease, ledger, approved, digest = _approved(tmp_path)
    assert approved.state is S.APPROVED and approved.approver == "bob"
    ran = []
    ledger.write(approved.write_id, service, lease["fence_token"], "acme", digest, lambda: ran.append(1))
    assert ran == [1] and ledger.get(approved.write_id).state is S.WRITTEN
    other = _approved(tmp_path / "second")
    assert _code(
        lambda: other[3].write(other[4].write_id, other[1], other[2]["fence_token"], "acme", "0" * 64, lambda: ran.append(2))
    ) == "GIT_WRITE_DIGEST_MISMATCH"
    assert ran == [1] and other[3].get(other[4].write_id).state is S.REFUSED


def test_an_unreviewed_write_and_a_changed_review_refuse(tmp_path: Path):
    _, service, lease, ledger, approved, digest = _approved(tmp_path)
    draft = ledger.draft(lease["checkout_id"], "alice")
    assert _code(lambda: ledger.write(draft.write_id, service, lease["fence_token"], "acme", digest, lambda: None)) == "GIT_WRITE_NOT_APPROVED"
    ledger.review(draft.write_id, digest)
    assert _code(lambda: ledger.approve(draft.write_id, "bob", "f" * 64)) == "GIT_WRITE_DIGEST_MISMATCH"
    assert ledger.revise(approved.write_id).state is S.DRAFTED
    assert ledger.get(approved.write_id).digest == "" and ledger.get(approved.write_id).approver == ""


def test_an_author_cannot_approve_their_own_write(tmp_path: Path):
    _, _, lease, ledger, _, digest = _approved(tmp_path)
    write = ledger.draft(lease["checkout_id"], "alice")
    ledger.review(write.write_id, digest)
    assert _code(lambda: ledger.approve(write.write_id, "alice", digest)) == "GIT_WRITE_NOT_APPROVED"
    assert ledger.get(write.write_id).state is S.REVIEWED


def test_a_lapsed_lease_refuses_the_write(tmp_path: Path):
    clock, service, lease, ledger, approved, digest = _approved(tmp_path, ttl=60)
    clock.now += timedelta(seconds=61)
    ran = []
    assert _code(lambda: ledger.write(approved.write_id, service, lease["fence_token"], "acme", digest, lambda: ran.append(1))) == "WORKSPACE_STATE_ILLEGAL"
    assert ran == [] and ledger.get(approved.write_id).state is S.REFUSED


def test_a_git_error_fails_the_write_and_a_terminal_write_takes_no_event(tmp_path: Path):
    _, service, lease, ledger, approved, digest = _approved(tmp_path)

    def broken():
        raise RuntimeError("git failed")

    with pytest.raises(RuntimeError):
        ledger.write(approved.write_id, service, lease["fence_token"], "acme", digest, broken)
    assert ledger.get(approved.write_id).state is S.FAILED
    assert _code(lambda: ledger.write(approved.write_id, service, lease["fence_token"], "acme", digest, lambda: None)) == "GIT_WRITE_STATE_ILLEGAL"
    assert _code(lambda: ledger.refuse(approved.write_id)) == "GIT_WRITE_STATE_ILLEGAL"
    assert _code(lambda: ledger.get("missing")) == "WORKSPACE_NOT_FOUND"
