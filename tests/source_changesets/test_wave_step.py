import asyncio

import pytest
from scion_sdk.source.client import SourceClient

from repository_manager.history_identity.discovery import SubprocessGitRunner
from repository_manager.source_changesets.models import (
    ImportPlan,
    MirrorTarget,
    SourceChangesetRefused,
    WaveRefusal,
)
from repository_manager.source_changesets.wave import wave_step
from tests.source_changesets.fakes import RecordedEngine, build_history

CRITERIA = {"history-clean": True, "gates-green": True}


def _step(repo, engine, **kw):
    return asyncio.run(
        wave_step(
            wave="w1",
            plan=ImportPlan(repo="demo", remote="origin"),
            client=SourceClient(engine),
            repo_path=repo,
            runner=SubprocessGitRunner(),
            **kw,
        )
    )


@pytest.mark.spec("RM-SCM-R004.1")
def test_step_and_reverse_on_a_fixture_repository(tmp_path):
    repo, trees = build_history(tmp_path, 5)
    engine = RecordedEngine(trees)
    mirror = MirrorTarget(repo="demo", host="gh", remote="m", branch="main")
    forward = _step(repo, engine, entry_criteria=CRITERIA, mirrors=[mirror])
    assert forward.primary == "engine" and forward.mirror_hosts == ("gh",)
    assert len(engine.history) == 5
    back = _step(repo, engine, entry_criteria=CRITERIA, reverse=True)
    assert back.primary == "git" and back.import_digest is None
    assert len(engine.history) == 5  # the reverse step imports nothing


@pytest.mark.spec("RM-SCM-R004.2")
def test_unmet_entry_criterion_refuses(tmp_path):
    repo, trees = build_history(tmp_path, 3)
    engine = RecordedEngine(trees)
    with pytest.raises(SourceChangesetRefused) as err:
        _step(repo, engine, entry_criteria={**CRITERIA, "gates-green": False})
    assert err.value.code is WaveRefusal.WAVE_ENTRY_UNMET
    assert engine.calls == []  # nothing imported


@pytest.mark.spec("RM-SCM-R004.3")
def test_step_and_reverse_receipts(tmp_path):
    repo, trees = build_history(tmp_path, 3)
    engine = RecordedEngine(trees)
    forward = _step(repo, engine, entry_criteria=CRITERIA)
    back = _step(repo, engine, entry_criteria=CRITERIA, reverse=True)
    assert (forward.wave, forward.repo, forward.primary) == ("w1", "demo", "engine")
    assert len(forward.import_digest) == 64 and len(forward.digest) == 64
    assert (back.wave, back.repo, back.primary) == ("w1", "demo", "git")
