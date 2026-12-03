import asyncio
from pathlib import Path

import pytest
from scion_sdk.source.client import SourceClient

from repository_manager.history_identity.discovery import SubprocessGitRunner
from repository_manager.source_changesets.mirror import mirror_changeset, pull_back
from repository_manager.source_changesets.models import (
    MirrorRefusal,
    MirrorTarget,
    SourceChangesetRefused,
)
from tests.history_identity_git_fixtures import commit, run_git
from tests.source_changesets.fakes import RecordedEngine, build_history


def _bare(root: Path, name: str) -> Path:
    bare = root / f"{name}.git"
    bare.mkdir(parents=True)
    run_git(bare, "init", "-q", "--bare", "-b", "main")
    return bare


def _setup(tmp_path):
    repo, trees = build_history(tmp_path, 3)
    bridge = _bare(tmp_path, "bridge")
    run_git(repo, "push", "-q", str(bridge), "main")
    mirrors = [_bare(tmp_path, "gh"), _bare(tmp_path, "gl")]
    targets = [
        MirrorTarget(repo="demo", host=m.stem, remote=str(m), branch="main")
        for m in mirrors
    ]
    tip = run_git(repo, "rev-parse", "HEAD").strip()
    return repo, bridge, mirrors, targets, trees[tip], tip


def _mirror(repo, bridge, tree, targets):
    return mirror_changeset(
        repo_path=repo,
        runner=SubprocessGitRunner(),
        bridge_remote=str(bridge),
        bridge_ref="refs/heads/main",
        changeset_id=tree,
        targets=targets,
    )


@pytest.mark.spec("RM-SCM-R002.2")
def test_land_pushes_and_mirror_commit_imports_back(tmp_path):
    repo, bridge, mirrors, targets, tree, tip = _setup(tmp_path)
    _mirror(repo, bridge, tree, targets)
    assert run_git(mirrors[0], "rev-parse", "main").strip() == tip
    # a commit made on the mirror comes back as one changeset
    clone = tmp_path / "work"
    run_git(tmp_path, "clone", "-q", "-b", "main", str(mirrors[0]), str(clone))
    run_git(clone, "config", "user.name", "M")
    run_git(clone, "config", "user.email", "m@example.test")
    new = commit(clone, "from mirror", filename="m.txt")
    run_git(clone, "push", "-q", "origin", "main")
    engine = RecordedEngine({new: run_git(clone, "rev-parse", "HEAD^{tree}").strip()})
    for line in run_git(repo, "log", "--format=%H %T", "main").splitlines():
        sha, tree_id = line.split()
        engine.history.append(
            {"revision": tree_id, "summary": f"Git-Commit: {sha}", "author": "x"}
        )
    receipt = asyncio.run(
        pull_back(
            targets[0],
            client=SourceClient(engine),
            repo_path=repo,
            runner=SubprocessGitRunner(),
        )
    )
    assert receipt.changesets == 1 and receipt.last_commit == new


@pytest.mark.spec("RM-SCM-R002.4")
def test_diverged_mirror_refuses_without_push(tmp_path):
    repo, bridge, mirrors, targets, tree, tip = _setup(tmp_path)
    # diverge the second mirror with an unrelated history
    stray = tmp_path / "stray"
    stray.mkdir()
    run_git(stray, "init", "-q", "-b", "main")
    run_git(stray, "config", "user.name", "S")
    run_git(stray, "config", "user.email", "s@example.test")
    commit(stray, "stray")
    run_git(stray, "push", "-q", str(mirrors[1]), "main")
    before = run_git(mirrors[0], "for-each-ref").strip()
    with pytest.raises(SourceChangesetRefused) as err:
        _mirror(repo, bridge, tree, targets)
    assert err.value.code is MirrorRefusal.MIRROR_DIVERGED
    assert run_git(mirrors[0], "for-each-ref").strip() == before  # no push anywhere


@pytest.mark.spec("RM-SCM-R002.4")
def test_push_never_forces(monkeypatch, tmp_path):
    repo, bridge, _m, targets, tree, _tip = _setup(tmp_path)
    seen = []
    real = SubprocessGitRunner.run

    def spy(self, r, args):
        seen.append(args)
        return real(self, r, args)

    monkeypatch.setattr(SubprocessGitRunner, "run", spy)
    _mirror(repo, bridge, tree, targets)
    pushes = [a for a in seen if a[0] == "push"]
    assert pushes and not any(
        f in a for a in pushes for f in ("--force", "--force-with-lease", "-f")
    )


@pytest.mark.spec("RM-SCM-R002.5")
def test_receipts_per_host(tmp_path):
    repo, bridge, _m, targets, tree, tip = _setup(tmp_path)
    receipts = _mirror(repo, bridge, tree, targets)
    assert [r.host for r in receipts] == ["gh", "gl"]
    assert all(
        (r.changeset_id, r.commit_sha, r.tree_hash) == (tree, tip, tree)
        for r in receipts
    )
