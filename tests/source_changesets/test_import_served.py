import asyncio
import json
from pathlib import Path
import subprocess
import sys
import tempfile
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


def _peak_rss_kib() -> int:
    """The peak memory of this process alone.

    ``ru_maxrss`` is not usable here: Linux carries the peak of the process that
    started this one over into it, so it reports the size of the pytest worker.
    """
    status = Path("/proc/self/status").read_text()
    return int(status.partition("VmHWM:")[2].split()[0])


def _run_import_once() -> dict:
    """One 1000-changeset import: its duration, changeset count and peak RSS."""
    with tempfile.TemporaryDirectory(prefix="rm-import-full-") as work:
        repo, trees = build_history(Path(work), 1000)
        engine = RecordedEngine(trees)
        started = time.monotonic()
        body = asyncio.run(
            call(engine, "rm_source_import", repository_id="demo", repo_path=str(repo))
        )
        return {
            "seconds": time.monotonic() - started,
            "changesets": body["changesets"],
            "maxrss_kib": _peak_rss_kib(),
        }


@pytest.mark.spec("RM-SCM-R001.6")
def test_import_full_history():
    # The bound measures the import itself, not the pytest worker's whole
    # session: a worker's lifetime high-water mark folds in every test that
    # ran before it. The import runs in a fresh child process and reports
    # its own peak RSS, duration and changeset count.
    script = (
        "import json\n"
        "from tests.source_changesets.test_import_served import _run_import_once\n"
        "print(json.dumps(_run_import_once()))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout.strip())
    assert result["seconds"] < 120
    assert result["changesets"] == 1000
    assert result["maxrss_kib"] < 512 * 1024  # KiB
