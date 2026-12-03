import asyncio
import resource
import time

import pytest

from tests.source_changesets.fakes import RecordedEngine, build_history
from tests.source_changesets.served import call


@pytest.mark.spec("RM-SCM-R001.3")
def test_rm_source_import_returns_receipt(tmp_path):
    repo, trees = build_history(tmp_path, 6)
    engine = RecordedEngine(trees)
    body = asyncio.run(
        call(engine, "rm_source_import", repository_id="demo", repo_path=str(repo))
    )
    assert body["status"] == "ok" and body["changesets"] == 6
    assert body["tree_hash_matches"] == [True] * 6 and len(body["digest"]) == 64


@pytest.mark.spec("RM-SCM-R001.6")
def test_import_full_history(tmp_path):
    repo, trees = build_history(tmp_path, 1000)
    engine = RecordedEngine(trees)
    started = time.monotonic()
    body = asyncio.run(
        call(engine, "rm_source_import", repository_id="demo", repo_path=str(repo))
    )
    assert time.monotonic() - started < 120
    assert body["changesets"] == 1000
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 512 * 1024  # KiB
