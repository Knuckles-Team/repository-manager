"""RM-IDENTITY-R008: lease-protected per-remote publication receipts."""

from __future__ import annotations

import stat
from pathlib import Path

import pytest

from repository_manager.history_identity.discovery import SubprocessGitRunner, discover
from repository_manager.history_identity.publish import RemoteState, publish_remotes
from tests.history_identity_git_fixtures import (
    add_bare_remote,
    commit,
    init_repo,
    run_git,
)


@pytest.mark.spec("RM-IDENTITY-R008")
def test_remote_drift_and_rejected_branch_yield_partial_receipt_not_success(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path / "repo")
    old = commit(repo, "one")
    roots = tmp_path / "remotes"
    add_bare_remote(repo, roots, "good")
    drift = add_bare_remote(repo, roots, "drift")
    locked = add_bare_remote(repo, roots, "locked")
    discovery = discover(repo)

    # drift: someone else advanced the remote branch after discovery
    other = tmp_path / "other"
    run_git(tmp_path, "clone", "-q", "-b", "main", str(drift), str(other))
    run_git(other, "config", "user.name", "O")
    run_git(other, "config", "user.email", "o@example.test")
    (other / "x.txt").write_text("x")
    run_git(other, "add", "-A")
    run_git(other, "commit", "-q", "-m", "drift")
    run_git(other, "push", "-q", "origin", "main")
    drifted_tip = run_git(drift, "rev-parse", "main").strip()

    # locked: a protected branch rejects the update
    hook = locked / "hooks" / "pre-receive"
    hook.write_text("#!/bin/sh\necho protected >&2\nexit 1\n")
    hook.chmod(hook.stat().st_mode | stat.S_IXUSR)

    run_git(repo, "reset", "-q", "--hard", old)
    new = commit(repo, "rewritten", filename="other.txt")

    report = publish_remotes(
        repo, discovery, {"refs/heads/main": new}, runner=SubprocessGitRunner()
    )
    states = {r.remote: r.state for r in report.receipts}
    assert states["good"] is RemoteState.COMPLETE
    assert states["drift"] is RemoteState.PENDING
    assert states["locked"] is RemoteState.REFUSED
    assert report.fleet_success is False
    assert run_git(drift, "rev-parse", "main").strip() == drifted_tip  # not overwritten
    by_remote = {r.remote: r for r in report.receipts}
    assert "moved since discovery" in by_remote["drift"].reconciliation
    assert "never lifts protection" in by_remote["locked"].reconciliation

    retry = publish_remotes(
        repo, discovery, {"refs/heads/main": new}, runner=SubprocessGitRunner()
    )
    assert run_git(drift, "rev-parse", "main").strip() == drifted_tip
    assert retry.fleet_success is False


@pytest.mark.spec("RM-IDENTITY-R008")
def test_all_remotes_complete_is_fleet_success(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo")
    old = commit(repo, "one")
    add_bare_remote(repo, tmp_path / "remotes", "a")
    add_bare_remote(repo, tmp_path / "remotes", "b")
    discovery = discover(repo)
    new = commit(repo, "two", filename="two.txt")
    report = publish_remotes(
        repo, discovery, {"refs/heads/main": new}, runner=SubprocessGitRunner()
    )
    assert report.fleet_success is True
    assert old != new
