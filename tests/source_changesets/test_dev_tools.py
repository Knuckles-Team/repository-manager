import asyncio
import base64

import pytest

from tests.source_changesets.fakes import RecordedEngine
from tests.source_changesets.served import call, tools

READS = {"tree", "blob", "diff", "history", "blame"}
WRITES = {"commit", "land", "revert"}


@pytest.mark.spec("RM-SCM-R003.1")
def test_eight_tools_and_their_hints():
    listed = asyncio.run(tools(RecordedEngine()))
    for op in READS | WRITES:
        tool = listed[f"rm_source_{op}"]
        hints = tool.annotations
        if op in READS:
            assert hints.read_only_hint is True and not hints.destructive_hint
        else:
            assert hints.destructive_hint is True and hints.read_only_hint is False


@pytest.mark.spec("RM-SCM-R003.2")
def test_conflict_refusal_passes_through_with_paths():
    engine = RecordedEngine()
    engine.refuse["commit"] = "conflict"
    body = asyncio.run(
        call(
            engine,
            "rm_source_commit",
            repository_id="r",
            branch="b",
            base_revision="x",
            message="m",
            changes=[{"path": "a.txt", "operation": "put", "content_base64": "YQ=="}],
        )
    )
    assert body["status"] == "refused" and body["reason"] == "conflict"
    assert body["paths"] == ["a.txt"]
    for reason in ("unauthorized", "not_found", "path_denied", "oversized"):
        engine.refuse["revert"] = reason
        out = asyncio.run(
            call(
                engine, "rm_source_revert", repository_id="r", branch="b", revision="x"
            )
        )
        assert out["reason"] == reason and "paths" not in out


@pytest.mark.spec("RM-SCM-R003.3")
def test_commit_and_land_through_arbora():
    engine = RecordedEngine()
    engine.landed_revision = "rev-landed"
    content = base64.b64encode(b"hello\n").decode()
    committed = asyncio.run(
        call(
            engine,
            "rm_source_commit",
            repository_id="r",
            branch="work",
            base_revision="root",
            message="edit",
            changes=[{"path": "a.txt", "operation": "put", "content_base64": content}],
        )
    )
    assert committed["revision"]
    landed = asyncio.run(
        call(engine, "rm_source_land", repository_id="r", branch="work", target="main")
    )
    assert landed["revision"] == "rev-landed"
    blob = asyncio.run(
        call(engine, "rm_source_blob", repository_id="r", ref="main", path="a.txt")
    )
    assert base64.b64decode(blob["content_base64"]) == b"hello\n"
