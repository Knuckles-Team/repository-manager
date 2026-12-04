"""RM-IDENTITY-R008: lease-protected per-remote publication with receipts.

:func:`publish_remotes` pushes each rewritten ref to each configured remote
with ``--force-with-lease=<ref>:<expected old sha>``, where the expected old
value comes from the :class:`RepositoryDiscovery` bound by the approval. A
remote that moved since discovery (drift) is never overwritten, and a
protected ref that rejects the update is reported as refused; this module
never lifts protection. The report is fleet-wide success only when every
remote is ``complete``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from repository_manager.history_identity.discovery import (
    GitCommandError,
    GitRunner,
    RepositoryDiscovery,
)


class RemoteState(StrEnum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    REFUSED = "refused"
    PENDING = "pending"


@dataclass(frozen=True)
class RefOutcome:
    ref: str
    state: str  # "pushed", "drifted", "refused" or "skipped"
    detail: str = ""


@dataclass(frozen=True)
class RemoteReceipt:
    remote: str
    state: RemoteState
    refs: tuple[RefOutcome, ...]
    reconciliation: str


@dataclass(frozen=True)
class PublishReport:
    receipts: tuple[RemoteReceipt, ...]

    @property
    def fleet_success(self) -> bool:
        return bool(self.receipts) and all(
            r.state is RemoteState.COMPLETE for r in self.receipts
        )


def _expected_old(discovery: RepositoryDiscovery, remote: str, ref: str) -> str | None:
    by_name = {r.name: r.target_sha for r in discovery.refs}
    if ref.startswith("refs/heads/"):
        return by_name.get(f"refs/remotes/{remote}/{ref[len('refs/heads/') :]}")
    return by_name.get(ref)


def _classify_failure(message: str) -> str:
    lowered = message.lower()
    if "stale info" in lowered or "fetch first" in lowered:
        return "drifted"
    return "refused"


def _push_one(
    repo: Path, runner: GitRunner, remote: str, ref: str, new_sha: str, old: str | None
) -> RefOutcome:
    lease = f"--force-with-lease={ref}:{old or ''}"
    try:
        runner.run(repo, ("push", lease, remote, f"{new_sha}:{ref}"))
    except GitCommandError as exc:
        return RefOutcome(ref, _classify_failure(str(exc)), str(exc))
    return RefOutcome(ref, "pushed")


def _remote_state(outcomes: tuple[RefOutcome, ...]) -> RemoteState:
    pushed = sum(o.state == "pushed" for o in outcomes)
    if outcomes and pushed == len(outcomes):
        return RemoteState.COMPLETE
    if pushed:
        return RemoteState.PARTIAL
    if outcomes and all(o.state == "refused" for o in outcomes):
        return RemoteState.REFUSED
    return RemoteState.PENDING


def _reconciliation(remote: str, outcomes: tuple[RefOutcome, ...]) -> str:
    notes = []
    for o in outcomes:
        if o.state == "drifted":
            notes.append(
                f"{o.ref}: {remote} moved since discovery; re-run discovery and "
                "approval, nothing was overwritten"
            )
        elif o.state == "refused":
            notes.append(
                f"{o.ref}: {remote} refused the update (protected ref); an "
                "administrator must allow it, this tool never lifts protection"
            )
    return "; ".join(notes)


def publish_remotes(
    repo: Path,
    discovery: RepositoryDiscovery,
    new_shas: dict[str, str],
    *,
    runner: GitRunner,
) -> PublishReport:
    """Publish each ref in ``new_shas`` to each remote of ``discovery``."""
    receipts: list[RemoteReceipt] = []
    for remote in discovery.remotes:
        outcomes = tuple(
            _push_one(
                repo,
                runner,
                remote,
                ref,
                new_sha,
                _expected_old(discovery, remote, ref),
            )
            for ref, new_sha in sorted(new_shas.items())
        )
        receipts.append(
            RemoteReceipt(
                remote=remote,
                state=_remote_state(outcomes),
                refs=outcomes,
                reconciliation=_reconciliation(remote, outcomes),
            )
        )
    return PublishReport(receipts=tuple(receipts))
