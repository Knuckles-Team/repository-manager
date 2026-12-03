import asyncio

import pytest
from scion_sdk.source.client import SourceClient

from repository_manager.history_identity.discovery import SubprocessGitRunner
from repository_manager.source_changesets.importer import import_history
from repository_manager.source_changesets.models import (
    ImportPlan,
    ImportRefusal,
    SourceChangesetRefused,
)
from tests.history_identity_git_fixtures import init_repo, run_git
from tests.source_changesets.fakes import RecordedEngine, build_history

PLAN = ImportPlan(repo="demo", remote="origin")


def _run(repo, engine):
    return asyncio.run(
        import_history(
            PLAN,
            client=SourceClient(engine),
            repo_path=repo,
            runner=SubprocessGitRunner(),
        )
    )


@pytest.mark.spec("RM-SCM-R001.2")
def test_import_is_incremental(tmp_path):
    repo, trees = build_history(tmp_path, 50)
    engine = RecordedEngine(trees)
    assert _run(repo, engine).changesets == 50
    assert len(engine.history) == 50
    assert _run(repo, engine).changesets == 0
    assert len(engine.history) == 50
    # topological order: the root commit is submitted first
    first = [p for op, p in engine.calls if op == "commit"][0]
    assert first["base_revision"] == "root"


@pytest.mark.spec("RM-SCM-R001.2")
def test_author_message_and_trailers_are_kept(tmp_path):
    repo = init_repo(tmp_path / "r")
    (repo / "a.txt").write_text("a\n")
    run_git(repo, "add", "-A")
    run_git(
        repo,
        "commit",
        "-q",
        "-m",
        "subject\n\nbody\n\nReviewed-by: Ada <ada@example.test>",
        env={"GIT_AUTHOR_NAME": "Ada", "GIT_AUTHOR_EMAIL": "ada@example.test"},
    )
    engine = RecordedEngine()
    sha = run_git(repo, "rev-parse", "HEAD").strip()
    engine.trees[sha] = run_git(repo, "rev-parse", "HEAD^{tree}").strip()
    _run(repo, engine)
    message = [p for op, p in engine.calls if op == "commit"][0]["message"]
    assert "Reviewed-by: Ada <ada@example.test>" in message
    assert "Git-Author: Ada <ada@example.test>" in message
    assert message.startswith("subject\n\nbody")


@pytest.mark.spec("RM-SCM-R001.4")
def test_refusals_leave_no_partial_changeset(tmp_path):
    repo, trees = build_history(tmp_path, 5)
    engine = RecordedEngine(trees)
    sha = run_git(repo, "rev-parse", "HEAD~2").strip()
    engine.wrong_trees.add(sha)
    with pytest.raises(SourceChangesetRefused) as err:
        _run(repo, engine)
    assert err.value.code is ImportRefusal.IMPORT_TREE_MISMATCH
    assert len(engine.history) == 3  # prior changesets kept, nothing after the mismatch

    shallow = tmp_path / "shallow"
    run_git(tmp_path, "clone", "-q", "--depth", "1", f"file://{repo}", str(shallow))
    fresh = RecordedEngine(trees)
    with pytest.raises(SourceChangesetRefused) as err:
        _run(shallow, fresh)
    assert err.value.code is ImportRefusal.IMPORT_SHALLOW_HISTORY
    assert fresh.calls == []


@pytest.mark.spec("RM-SCM-R001.5")
def test_receipt_fields(tmp_path):
    repo, trees = build_history(tmp_path, 4)
    receipt = _run(repo, RecordedEngine(trees))
    assert receipt.repo == "demo" and receipt.commits == 4 == receipt.changesets
    assert receipt.tree_hash_matches == (True,) * 4
    assert receipt.last_commit == run_git(repo, "rev-parse", "HEAD").strip()
    assert (
        receipt.first_commit
        == run_git(repo, "rev-list", "--max-parents=0", "HEAD").strip()
    )
