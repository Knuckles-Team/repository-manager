"""The git write machine: a write to git needs an approved changeset bound to its digest.

A write is Drafted, Reviewed, Approved, Written, Refused or Failed. The state is one
column of the stored record and ``GitWriteLedger._apply`` is its only writer. ``Review``
and ``Approve`` carry the digest of the changeset; ``Revise`` returns the write to Drafted
and clears the approval, so an approval never outlives a change of content.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import threading
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from repository_manager.workspace_checkout import WorkspaceCheckouts
from repository_manager.workspace_refusal import (
    GIT_WRITE_DIGEST_MISMATCH,
    GIT_WRITE_NOT_APPROVED,
    GIT_WRITE_SELF_APPROVAL,
    GIT_WRITE_STATE_ILLEGAL,
    WORKSPACE_NOT_FOUND,
    WorkspaceRefusal,
)


class GitWriteState(StrEnum):
    """The closed set of git write states."""

    DRAFTED = "drafted"
    REVIEWED = "reviewed"
    APPROVED = "approved"
    WRITTEN = "written"
    REFUSED = "refused"
    FAILED = "failed"


class GitWriteEvent(StrEnum):
    """The closed set of git write events."""

    REVIEW = "review"
    APPROVE = "approve"
    REVISE = "revise"
    WRITE = "write"
    REFUSE = "refuse"
    FAIL = "fail"


_S, _E = GitWriteState, GitWriteEvent

#: A write starts as a draft.
INITIAL = _S.DRAFTED
TERMINALS = (_S.WRITTEN, _S.REFUSED, _S.FAILED)

#: The one edge table of the git write (``RM-GOVERNANCE-R041.5``).
GIT_WRITE_EDGES: dict[tuple[GitWriteState, GitWriteEvent], GitWriteState] = {
    (_S.DRAFTED, _E.REVIEW): _S.REVIEWED,
    (_S.DRAFTED, _E.REFUSE): _S.REFUSED,
    (_S.REVIEWED, _E.APPROVE): _S.APPROVED,
    (_S.REVIEWED, _E.REVISE): _S.DRAFTED,
    (_S.REVIEWED, _E.REFUSE): _S.REFUSED,
    (_S.APPROVED, _E.REVISE): _S.DRAFTED,
    (_S.APPROVED, _E.WRITE): _S.WRITTEN,
    (_S.APPROVED, _E.REFUSE): _S.REFUSED,
    (_S.APPROVED, _E.FAIL): _S.FAILED,
}


def git_write_transition(state: GitWriteState, event: GitWriteEvent) -> GitWriteState:
    """The next state of ``state`` under ``event``; any other pair refuses."""
    try:
        return GIT_WRITE_EDGES[(GitWriteState(state), GitWriteEvent(event))]
    except KeyError:
        raise WorkspaceRefusal(
            GIT_WRITE_STATE_ILLEGAL, f"a {state} write does not accept {event}"
        ) from None


def changeset_digest(hunks: Iterable[str]) -> str:
    """The SHA-256 of the hunks of a changeset in order."""
    digest = hashlib.sha256()
    for hunk in hunks:
        digest.update(hashlib.sha256(hunk.encode()).digest())
    return digest.hexdigest()


Redeemer = Callable[..., Awaitable[Any]]


def _approval_parts(reference: str) -> tuple[str, str]:
    """The approval id and, when the verified proof carries it, the approver principal."""
    try:
        proof = json.loads(reference)
        return str(proof["approval_id"]), str(proof.get("approver") or "")
    except (ValueError, KeyError, TypeError, AttributeError):
        raise WorkspaceRefusal(
            GIT_WRITE_NOT_APPROVED, "the approval is not a proof"
        ) from None


def _default_redeemer() -> tuple[Redeemer, bool]:
    """The SDK redeemer, and whether the serving gate already redeemed this call."""
    try:
        from scion_sdk.mcp import approval
    except ImportError:
        raise WorkspaceRefusal(
            GIT_WRITE_NOT_APPROVED, "the approval verifier is unavailable"
        ) from None
    return approval.redeem, approval.gate_admitted()


async def _run(redeemer: Redeemer, reference: str, call: Mapping[str, Any]) -> None:
    await redeemer(reference, **call)


def _redeem_blocking(redeemer: Redeemer, reference: str, **call: Any) -> None:
    """Redeem once; a refusal of the verifier is ``GIT_WRITE_NOT_APPROVED`` with its code."""
    try:
        asyncio.run(_run(redeemer, reference, call))
    except WorkspaceRefusal:
        raise
    except Exception as refused:
        code = str(getattr(refused, "code", "approval_refused"))
        raise WorkspaceRefusal(GIT_WRITE_NOT_APPROVED, code) from None


@dataclass(frozen=True)
class GitWrite:
    """One stored write; ids and digests only, never a fence or a credential."""

    write_id: str
    checkout_id: str
    author: str
    state: GitWriteState
    digest: str
    approver: str


_SCHEMA = (
    "create table if not exists git_write("
    "write_id text primary key, checkout_id text not null, author text not null,"
    " state text not null, digest text not null, approver text not null)",
    "create table if not exists spent_approval(approval_id text primary key)",
)


class GitWriteLedger:
    """The stored git writes and the guarded events of the machine."""

    def __init__(self, path: str = ":memory:") -> None:
        if path != ":memory:":
            os.makedirs(os.path.dirname(path) or ".", mode=0o700, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        for statement in _SCHEMA:
            self._db.execute(statement)
        self._db.commit()
        if path != ":memory:":
            os.chmod(path, 0o600)
        self._lock = threading.Lock()

    @classmethod
    def for_tenant(cls, directory: str, tenant: str) -> GitWriteLedger:
        """The ledger file of one tenant under ``directory``; it is reloaded at start."""
        name = hashlib.sha256(tenant.encode()).hexdigest()[:32]
        return cls(os.path.join(directory, f"{name}.sqlite"))

    def _is_spent(self, approval_id: str) -> bool:
        with self._lock:
            return (
                self._db.execute(
                    "select 1 from spent_approval where approval_id=?", (approval_id,)
                ).fetchone()
                is not None
            )

    def draft(self, checkout_id: str, author: str) -> GitWrite:
        """Open a draft write on a checkout."""
        write = GitWrite(uuid.uuid4().hex, checkout_id, author, INITIAL, "", "")
        with self._lock, self._db:
            self._db.execute(
                "insert into git_write values (?, ?, ?, ?, ?, ?)",
                (write.write_id, checkout_id, author, write.state.value, "", ""),
            )
        return write

    def get(self, write_id: str) -> GitWrite:
        """The stored write."""
        with self._lock:
            row = self._db.execute(
                "select write_id, checkout_id, author, state, digest, approver"
                " from git_write where write_id=?",
                (write_id,),
            ).fetchone()
        if row is None:
            raise WorkspaceRefusal(WORKSPACE_NOT_FOUND, "the write is unknown")
        return GitWrite(row[0], row[1], row[2], GitWriteState(row[3]), row[4], row[5])

    def review(self, write_id: str, digest: str) -> GitWrite:
        """Review the changeset of ``digest``."""
        return self._apply(write_id, GitWriteEvent.REVIEW, digest=digest)

    def approve_from_proof(
        self,
        write_id: str,
        reference: str,
        *,
        tool: str,
        arguments: Mapping[str, Any],
        caller: str,
        redeem: Redeemer | None = None,
        now: datetime | None = None,
    ) -> GitWrite:
        """Approve the reviewed digest from a verified proof bound to this call.

        The approver is the identifier of the approval the verifier spent and the digest is
        the one reviewed; neither is a free parameter. The call arguments carry the claimed
        changeset digest, so the proof is bound to it. A proof the verifier does not accept,
        or that is bound to another call, refuses ``GIT_WRITE_NOT_APPROVED``.
        """
        current = self.get(write_id)
        git_write_transition(current.state, GitWriteEvent.APPROVE)
        if not reference:
            raise WorkspaceRefusal(GIT_WRITE_NOT_APPROVED, "the write has no approval")
        approval_id, principal = _approval_parts(reference)
        if principal and principal == current.author:
            raise WorkspaceRefusal(
                GIT_WRITE_SELF_APPROVAL, "the author cannot approve their own write"
            )
        if approval_id == current.author:
            raise WorkspaceRefusal(
                GIT_WRITE_NOT_APPROVED, "the author cannot approve their own write"
            )
        if self._is_spent(approval_id):
            raise WorkspaceRefusal(GIT_WRITE_NOT_APPROVED, "approval_spent")
        redeemer, admitted = _default_redeemer() if redeem is None else (redeem, False)
        if not admitted:
            _redeem_blocking(
                redeemer,
                reference,
                tool=tool,
                arguments=arguments,
                caller=caller,
                now=now or datetime.now(UTC),
            )
        return self._apply(
            write_id,
            GitWriteEvent.APPROVE,
            approver=principal or approval_id,
            spent=approval_id,
        )

    def revise(self, write_id: str) -> GitWrite:
        """Return a reviewed or approved write to Drafted and clear the approval."""
        return self._apply(write_id, GitWriteEvent.REVISE)

    def refuse(self, write_id: str) -> GitWrite:
        """Refuse a write that is not yet terminal."""
        return self._apply(write_id, GitWriteEvent.REFUSE)

    def write(
        self,
        write_id: str,
        checkouts: WorkspaceCheckouts,
        fence_token: str,
        tenant: str | None,
        content_digest: str,
        action: Callable[[], Any],
    ) -> Any:
        """Run ``action`` only for an Approved write under a live lease and an equal digest."""
        current = self.get(write_id)
        if current.state in (GitWriteState.DRAFTED, GitWriteState.REVIEWED):
            raise WorkspaceRefusal(GIT_WRITE_NOT_APPROVED, "the write is not approved")
        git_write_transition(current.state, GitWriteEvent.WRITE)
        try:
            checkouts.require_live(current.checkout_id, fence_token, tenant)
        except WorkspaceRefusal:
            self._apply(write_id, GitWriteEvent.REFUSE)
            raise
        if content_digest != current.digest:
            self._apply(write_id, GitWriteEvent.REFUSE)
            raise WorkspaceRefusal(
                GIT_WRITE_DIGEST_MISMATCH, "the content changed after the approval"
            )
        try:
            result = action()
        except Exception:
            self._apply(write_id, GitWriteEvent.FAIL)
            raise
        self._apply(write_id, GitWriteEvent.WRITE)
        return result

    def _apply(
        self,
        write_id: str,
        event: GitWriteEvent,
        *,
        digest: str | None = None,
        approver: str | None = None,
        spent: str | None = None,
    ) -> GitWrite:
        """The only writer of the stored state."""
        with self._lock, self._db:
            row = self._db.execute(
                "select state, digest, approver from git_write where write_id=?",
                (write_id,),
            ).fetchone()
            if row is None:
                raise WorkspaceRefusal(WORKSPACE_NOT_FOUND, "the write is unknown")
            target = git_write_transition(GitWriteState(row[0]), event)
            kept_digest, kept_approver = row[1], row[2]
            if event is GitWriteEvent.REVIEW:
                kept_digest = digest or ""
            if event is GitWriteEvent.APPROVE:
                kept_approver = approver or ""
            if event is GitWriteEvent.REVISE:
                kept_digest, kept_approver = "", ""
            self._db.execute(
                "update git_write set state=?, digest=?, approver=? where write_id=?",
                (target.value, kept_digest, kept_approver, write_id),
            )
            if spent:
                self._db.execute(
                    "insert or ignore into spent_approval values (?)", (spent,)
                )
        return self.get(write_id)
