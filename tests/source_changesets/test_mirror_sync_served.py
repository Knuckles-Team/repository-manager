import asyncio
import time

import pytest

from tests.history_identity_git_fixtures import run_git
from tests.source_changesets.fakes import RecordedEngine
from tests.source_changesets.served import call
from tests.source_changesets.test_mirror import _setup


def _land(tmp_path):
    repo, bridge, mirrors, targets, tree, tip = _setup(tmp_path)
    engine = RecordedEngine()
    engine.landed_revision = tree
    started = time.monotonic()
    body = asyncio.run(
        call(
            engine,
            "rm_source_land",
            repository_id="demo",
            branch="work",
            target="main",
            repo_path=str(repo),
            bridge_remote=str(bridge),
            mirror_targets=[
                {"host": t.host, "remote": t.remote, "branch": t.branch}
                for t in targets
            ],
        )
    )
    return body, mirrors, tree, tip, time.monotonic() - started


@pytest.mark.spec("RM-SCM-R002.3")
def test_land_through_arbora_observes_mirror_push(tmp_path):
    body, mirrors, tree, tip, _ = _land(tmp_path)
    assert [m["host"] for m in body["mirror"]] == ["gh", "gl"]
    assert run_git(mirrors[1], "rev-parse", "main").strip() == tip


@pytest.mark.spec("RM-SCM-R002.6")
def test_land_then_mirror(tmp_path):
    body, mirrors, tree, tip, elapsed = _land(tmp_path)
    assert elapsed < 60
    assert run_git(mirrors[0], "rev-parse", "main^{tree}").strip() == tree
    assert body["mirror"][0]["tree_hash"] == tree
