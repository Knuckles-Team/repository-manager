"""The git write machine: a test per edge and per refused pair, the digest, the approver and the lease."""

from __future__ import annotations

import json
import os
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
    assert not [
        pair for pair in GIT_WRITE_EDGES if pair[0] in (S.WRITTEN, S.REFUSED, S.FAILED)
    ]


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


class _Refused(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class _Verifier:
    """A redeemer that binds a proof to one tool and caller and spends it once."""

    def __init__(self) -> None:
        self.spent: set[str] = set()

    async def __call__(self, reference, *, tool, arguments, caller, now):
        proof = json.loads(reference)
        if proof["tool"] != tool or proof["caller"] != caller:
            raise _Refused("approval_unbound")
        if proof["approval_id"] in self.spent:
            raise _Refused("approval_spent")
        self.spent.add(proof["approval_id"])


def _proof(
    approval_id: str = "ap-1",
    tool: str = "rm_workspace_vcs_commit",
    caller: str = "alice",
) -> str:
    return json.dumps({"approval_id": approval_id, "tool": tool, "caller": caller})


def _approve(ledger, write_id, reference=None, *, verifier=None, caller="alice"):
    return ledger.approve_from_proof(
        write_id,
        _proof() if reference is None else reference,
        tool="rm_workspace_vcs_commit",
        arguments={"checkout_id": "c"},
        caller=caller,
        redeem=verifier or _Verifier(),
    )


def _approved(tmp_path: Path, ttl: int = 600):
    clock = _Clock()
    service = fx.make_service(tmp_path, fx.make_repository(tmp_path), clock=clock)
    lease = service.allocate(
        AllocateRequest("acme", "alice", "proj", "feat/x", "main", "local", ttl, "k")
    )
    ledger = GitWriteLedger()
    digest = changeset_digest(["@@ a", "@@ b"])
    write = ledger.draft(lease["checkout_id"], "alice")
    ledger.review(write.write_id, digest)
    approved = _approve(ledger, write.write_id)
    return clock, service, lease, ledger, approved, digest


def test_a_write_needs_the_approved_digest(tmp_path: Path):
    _, service, lease, ledger, approved, digest = _approved(tmp_path)
    assert approved.state is S.APPROVED and approved.approver == "ap-1"
    ran = []
    ledger.write(
        approved.write_id,
        service,
        lease["fence_token"],
        "acme",
        digest,
        lambda: ran.append(1),
    )
    assert ran == [1] and ledger.get(approved.write_id).state is S.WRITTEN
    other = _approved(tmp_path / "second")
    assert (
        _code(
            lambda: other[3].write(
                other[4].write_id,
                other[1],
                other[2]["fence_token"],
                "acme",
                "0" * 64,
                lambda: ran.append(2),
            )
        )
        == "GIT_WRITE_DIGEST_MISMATCH"
    )
    assert ran == [1] and other[3].get(other[4].write_id).state is S.REFUSED


def test_an_unreviewed_write_and_a_changed_review_refuse(tmp_path: Path):
    _, service, lease, ledger, approved, digest = _approved(tmp_path)
    draft = ledger.draft(lease["checkout_id"], "alice")
    assert (
        _code(
            lambda: ledger.write(
                draft.write_id,
                service,
                lease["fence_token"],
                "acme",
                digest,
                lambda: None,
            )
        )
        == "GIT_WRITE_NOT_APPROVED"
    )
    ledger.review(draft.write_id, digest)
    assert (
        _code(lambda: _approve(ledger, draft.write_id, "")) == "GIT_WRITE_NOT_APPROVED"
    )
    assert (
        _code(lambda: _approve(ledger, draft.write_id, "not json"))
        == "GIT_WRITE_NOT_APPROVED"
    )
    assert ledger.revise(approved.write_id).state is S.DRAFTED
    assert (
        ledger.get(approved.write_id).digest == ""
        and ledger.get(approved.write_id).approver == ""
    )


def test_an_author_cannot_approve_their_own_write(tmp_path: Path):
    _, _, lease, ledger, _, digest = _approved(tmp_path)
    write = ledger.draft(lease["checkout_id"], "ap-9")
    ledger.review(write.write_id, digest)
    assert (
        _code(lambda: _approve(ledger, write.write_id, _proof("ap-9")))
        == "GIT_WRITE_NOT_APPROVED"
    )
    assert ledger.get(write.write_id).state is S.REVIEWED


def test_a_proof_for_another_call_or_caller_or_a_spent_proof_refuses_and_a_free_digest_is_not_taken(
    tmp_path: Path,
):
    _, _, lease, ledger, _, digest = _approved(tmp_path)
    verifier = _Verifier()
    write = ledger.draft(lease["checkout_id"], "alice")
    ledger.review(write.write_id, digest)
    assert (
        _code(
            lambda: _approve(
                ledger,
                write.write_id,
                _proof(tool="rm_workspace_vcs_push"),
                verifier=verifier,
            )
        )
        == "GIT_WRITE_NOT_APPROVED"
    )
    assert (
        _code(
            lambda: _approve(
                ledger, write.write_id, caller="mallory", verifier=verifier
            )
        )
        == "GIT_WRITE_NOT_APPROVED"
    )
    approved = _approve(ledger, write.write_id, _proof("ap-5"), verifier=verifier)
    assert approved.digest == digest and approved.approver == "ap-5"
    second = ledger.draft(lease["checkout_id"], "alice")
    ledger.review(second.write_id, digest)
    assert (
        _code(
            lambda: _approve(ledger, second.write_id, _proof("ap-5"), verifier=verifier)
        )
        == "GIT_WRITE_NOT_APPROVED"
    )
    assert ledger.get(second.write_id).state is S.REVIEWED
    assert not hasattr(ledger, "approve")


def test_a_lapsed_lease_refuses_the_write(tmp_path: Path):
    clock, service, lease, ledger, approved, digest = _approved(tmp_path, ttl=60)
    clock.now += timedelta(seconds=61)
    ran = []
    assert (
        _code(
            lambda: ledger.write(
                approved.write_id,
                service,
                lease["fence_token"],
                "acme",
                digest,
                lambda: ran.append(1),
            )
        )
        == "WORKSPACE_STATE_ILLEGAL"
    )
    assert ran == [] and ledger.get(approved.write_id).state is S.REFUSED


def test_a_git_error_fails_the_write_and_a_terminal_write_takes_no_event(
    tmp_path: Path,
):
    _, service, lease, ledger, approved, digest = _approved(tmp_path)

    def broken():
        raise RuntimeError("git failed")

    with pytest.raises(RuntimeError):
        ledger.write(
            approved.write_id, service, lease["fence_token"], "acme", digest, broken
        )
    assert ledger.get(approved.write_id).state is S.FAILED
    assert (
        _code(
            lambda: ledger.write(
                approved.write_id,
                service,
                lease["fence_token"],
                "acme",
                digest,
                lambda: None,
            )
        )
        == "GIT_WRITE_STATE_ILLEGAL"
    )
    assert _code(lambda: ledger.refuse(approved.write_id)) == "GIT_WRITE_STATE_ILLEGAL"
    assert _code(lambda: ledger.get("missing")) == "WORKSPACE_NOT_FOUND"


def test_a_restart_keeps_the_writes_and_a_spent_approval_stays_spent(tmp_path: Path):
    path = str(tmp_path / "ledgers" / "tenant.sqlite")
    ledger = GitWriteLedger(path)
    digest = changeset_digest(["@@ a"])
    write = ledger.draft("lane-1", "alice")
    ledger.review(write.write_id, digest)
    _approve(ledger, write.write_id, _proof("ap-7"))
    reloaded = GitWriteLedger(path)
    kept = reloaded.get(write.write_id)
    assert (kept.state, kept.digest, kept.approver) == (S.APPROVED, digest, "ap-7")
    again = reloaded.draft("lane-1", "alice")
    reloaded.review(again.write_id, digest)
    assert (
        _code(lambda: _approve(reloaded, again.write_id, _proof("ap-7")))
        == "GIT_WRITE_NOT_APPROVED"
    )
    assert oct(os.stat(path).st_mode & 0o777) == "0o600"


def test_two_tenants_have_two_ledger_files(tmp_path: Path):
    a = GitWriteLedger.for_tenant(str(tmp_path), "acme")
    b = GitWriteLedger.for_tenant(str(tmp_path), "other")
    write = a.draft("lane", "alice")
    assert _code(lambda: b.get(write.write_id)) == "WORKSPACE_NOT_FOUND"
    assert len(list(tmp_path.glob("*.sqlite"))) == 2


def test_the_verified_approver_principal_is_stored_and_the_author_cannot_be_it(
    tmp_path: Path,
):
    _, _, lease, ledger, _, digest = _approved(tmp_path)
    write = ledger.draft(lease["checkout_id"], "alice")
    ledger.review(write.write_id, digest)
    own = json.dumps(
        {
            "approval_id": "ap-8",
            "tool": "rm_workspace_vcs_commit",
            "caller": "alice",
            "approver": "alice",
        }
    )
    assert (
        _code(lambda: _approve(ledger, write.write_id, own))
        == "GIT_WRITE_SELF_APPROVAL"
    )
    other = json.dumps(
        {
            "approval_id": "ap-9",
            "tool": "rm_workspace_vcs_commit",
            "caller": "alice",
            "approver": "bob",
        }
    )
    assert _approve(ledger, write.write_id, other).approver == "bob"
