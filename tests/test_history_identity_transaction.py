"""RM-IDENTITY-R007: backup refs, quarantine staging, atomic ref update."""

from __future__ import annotations

from pathlib import Path

import pytest

from repository_manager.history_identity.discovery import (
    GitCommandError,
    SubprocessGitRunner,
    discover,
)
from repository_manager.history_identity.transaction import (
    BACKUP_ROOT,
    QUARANTINE_ROOT,
    RefUpdate,
    TransactionError,
    stage_and_update,
)
from tests.history_identity_git_fixtures import commit, init_repo, run_git


class FailingRunner:
    """Delegates to git but raises on the Nth call (0-based)."""

    def __init__(self, fail_at: int | None) -> None:
        self.inner = SubprocessGitRunner()
        self.fail_at = fail_at
        self.calls = 0

    def _tick(self) -> None:
        index = self.calls
        self.calls += 1
        if index == self.fail_at:
            raise GitCommandError("injected failure")

    def run(self, repo: Path, args: tuple[str, ...]) -> str:
        self._tick()
        return self.inner.run(repo, args)

    def run_bytes(self, repo: Path, args: tuple[str, ...]) -> bytes:
        self._tick()
        return self.inner.run_bytes(repo, args)

    def run_input(self, repo: Path, args: tuple[str, ...], stdin: str) -> str:
        self._tick()
        return self.inner.run_input(repo, args, stdin)

    def run_input_bytes(self, repo: Path, args: tuple[str, ...], stdin: str) -> bytes:
        self._tick()
        return self.inner.run_input_bytes(repo, args, stdin)


def _setup(tmp_path: Path) -> tuple[Path, tuple[RefUpdate, ...], str, str]:
    repo = init_repo(tmp_path / "repo")
    old = commit(repo, "one")
    run_git(repo, "branch", "side")
    new = commit(repo, "two")  # stands for the rewritten commit
    run_git(repo, "reset", "-q", "--hard", old)
    updates = (RefUpdate("refs/heads/main", old, new),)
    return repo, updates, old, new


def _ref(repo: Path, ref: str) -> str:
    try:
        return run_git(repo, "rev-parse", "--verify", "--quiet", ref).strip()
    except Exception:
        return ""


@pytest.mark.spec("RM-IDENTITY-R007")
def test_failure_before_update_leaves_old_refs_and_backups_restore_after_update(
    tmp_path: Path,
) -> None:
    repo, updates, old, new = _setup(tmp_path)
    clean = FailingRunner(None)
    stage_and_update(repo, updates, runner=clean, map_dir=tmp_path / "m0")
    total_calls = clean.calls
    assert _ref(repo, "refs/heads/main") == new
    receipt_backups = run_git(repo, "for-each-ref", BACKUP_ROOT).split()
    assert old in receipt_backups  # backup restores the old history
    run_git(repo, "update-ref", "refs/heads/main", old, new)  # rollback from backup

    for fail_at in range(total_calls - len(updates)):
        repo2, updates2, old2, new2 = _setup(tmp_path / f"case{fail_at}")
        with pytest.raises(TransactionError):
            stage_and_update(
                repo2,
                updates2,
                runner=FailingRunner(fail_at),
                map_dir=tmp_path / f"m{fail_at}",
            )
        assert _ref(repo2, "refs/heads/main") == old2, fail_at
        assert not run_git(repo2, "for-each-ref", QUARANTINE_ROOT).strip(), fail_at


@pytest.mark.spec("RM-IDENTITY-R007")
def test_backup_refs_are_collision_safe_and_object_map_is_content_addressed(
    tmp_path: Path,
) -> None:
    repo, updates, old, new = _setup(tmp_path)
    runner = SubprocessGitRunner()
    receipt = stage_and_update(repo, updates, runner=runner, map_dir=tmp_path / "maps")
    assert Path(receipt.object_map_path).name.startswith(receipt.token)
    assert Path(receipt.object_map_path).read_text().count(new) == 1
    run_git(repo, "update-ref", "refs/heads/main", old, new)
    with pytest.raises(TransactionError, match="backup"):
        stage_and_update(repo, updates, runner=runner, map_dir=tmp_path / "maps")
    # recovery anchors do not read as hidden refs on a later discovery
    assert all(not r.name.startswith("refs/backup") for r in discover(repo).refs)
