"""CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R004: code reads from the graph.

The read tools answer through the engine's served source surface: a recorded
engine (a fake ``SourceTransport`` that records every operation) answers tree
and blame reads, and only a repository the engine reports absent falls back to
the registered clone. An unreachable engine is a reported failure, never a
silent local read. The ingest clause is proven at the end: the repository
ingest submits through the SDK's ``SourceIngest`` channel.
"""

from __future__ import annotations

import asyncio
import base64
import subprocess
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from typing import Any

import pytest
from fastmcp import Client, FastMCP
from medulla.generated.source_ingestion import SourceIngestionRequest
from scion_sdk.ingest import KnowledgeIngest

from repository_manager.kg_ingest import ingest_repositories
from repository_manager.mcp_tools.code_reads import register_code_read_tools
from repository_manager.mcp_tools.context import McpToolContext

pytestmark = pytest.mark.spec("CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R004")

_SHA = "a" * 40


def _git(args: list[str], cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True)


class _RecordedEngine:
    """The fake source transport: records every operation, answers as told."""

    def __init__(self, results: dict[str, dict[str, Any]] | None = None):
        self.results = results or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.unreachable = False

    async def call(self, operation: str, payload: Any) -> dict[str, Any]:
        self.calls.append((operation, dict(payload)))
        if self.unreachable:
            raise ConnectionError("the engine is down")
        answer = self.results.get(operation)
        if answer is None:
            return {"status": "refused", "reason": "not_found"}
        return answer


def _context(clone: Path | None) -> McpToolContext:
    """A context whose workspace resolves *clone* (or nothing)."""

    def resolve(git: Any, spec: str) -> str:
        return str(clone) if clone is not None else "/nonexistent"

    return McpToolContext(
        get_git_instance=lambda: SimpleNamespace(),
        resolve_repo_dir=resolve,
        resolve_commit_code_target=lambda path: (None, None),
        submit_job=lambda *a, **k: {},
        cancel_job=lambda *a, **k: {},
        get_job_status=lambda *a, **k: {},
        last_failed_repos=list,
        wait_for_jobs_and_run=lambda *a, **k: None,
        jobs={},
        jobs_lock=RLock(),
        default_workspace="",
        default_workspace_yml="",
    )


def _server(engine: _RecordedEngine, clone: Path | None) -> FastMCP:
    mcp = FastMCP("repository-manager-code-reads-test")
    register_code_read_tools(
        mcp,
        context=_context(clone),
        transport_factory=lambda: engine,
    )
    return mcp


def _call(server: FastMCP, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    async def run() -> dict[str, Any]:
        async with Client(server) as client:
            result = await client.call_tool(tool, arguments)
        content = result.structured_content
        assert isinstance(content, dict)
        return content

    return asyncio.run(run())


def _tree_answer() -> dict[str, Any]:
    return {
        "status": "ok",
        "result": {
            "entries": [
                {"path": "pkg/a.py", "mode": "100644", "digest": _SHA, "size": 12}
            ],
            "revision": _SHA,
        },
    }


def _blame_answer() -> dict[str, Any]:
    return {
        "status": "ok",
        "result": {
            "lines": [{"line": 1, "revision": _SHA, "author": "tester"}],
            "revision": _SHA,
        },
    }


def test_tree_and_blame_read_from_the_engine() -> None:
    engine = _RecordedEngine({"tree": _tree_answer(), "blame": _blame_answer()})
    server = _server(engine, clone=None)

    tree = _call(
        server, "repository_tree", {"repository": "demo", "ref": "main", "path": "pkg"}
    )
    assert tree["status"] == "ok"
    assert tree["source"] == "engine"
    assert tree["entries"] == [
        {"path": "pkg/a.py", "mode": "100644", "digest": _SHA, "size": 12}
    ]

    blame = _call(
        server,
        "repository_blame",
        {"repository": "demo", "ref": "main", "path": "pkg/a.py"},
    )
    assert blame["status"] == "ok"
    assert blame["source"] == "engine"
    assert blame["lines"] == [{"line": 1, "revision": _SHA, "author": "tester"}]

    assert [name for name, _ in engine.calls] == ["tree", "blame"]


def test_absent_repository_falls_back_to_the_clone(tmp_path: Path) -> None:
    clone = tmp_path / "clone"
    clone.mkdir()
    _git(["init", "-q", "-b", "main"], clone)
    _git(["config", "user.email", "reads@test"], clone)
    _git(["config", "user.name", "reads"], clone)
    (clone / "a.txt").write_text("hello\n")
    _git(["add", "-A"], clone)
    _git(["commit", "-q", "-m", "base"], clone)

    # The engine holds nothing: every operation answers not_found.
    engine = _RecordedEngine()
    server = _server(engine, clone=clone)

    file = _call(
        server,
        "repository_file",
        {"repository": "clone", "ref": "HEAD", "path": "a.txt"},
    )
    assert file["status"] == "ok"
    assert file["source"] == "clone"
    assert base64.b64decode(file["content_base64"]) == b"hello\n"

    tree = _call(
        server, "repository_tree", {"repository": "clone", "ref": "HEAD", "path": ""}
    )
    assert tree["status"] == "ok"
    assert tree["source"] == "clone"
    assert [entry["path"] for entry in tree["entries"]] == ["a.txt"]

    blame = _call(
        server,
        "repository_blame",
        {"repository": "clone", "ref": "HEAD", "path": "a.txt"},
    )
    assert blame["status"] == "ok"
    assert blame["source"] == "clone"
    assert blame["lines"][0]["line"] == 1

    search = _call(
        server, "repository_search", {"repository": "clone", "query": "a.txt"}
    )
    assert search["status"] == "ok"
    assert search["source"] == "clone"
    assert search["matches"] == ["a.txt"]


def test_unreachable_engine_reports_failure_without_fallback(
    tmp_path: Path,
) -> None:
    clone = tmp_path / "clone"
    clone.mkdir()
    _git(["init", "-q", "-b", "main"], clone)
    _git(["config", "user.email", "reads@test"], clone)
    _git(["config", "user.name", "reads"], clone)
    (clone / "a.txt").write_text("hello\n")
    _git(["add", "-A"], clone)
    _git(["commit", "-q", "-m", "base"], clone)

    engine = _RecordedEngine()
    engine.unreachable = True
    server = _server(engine, clone=clone)

    result = _call(
        server,
        "repository_file",
        {"repository": "clone", "ref": "HEAD", "path": "a.txt"},
    )
    assert result["status"] == "refused"
    assert result["reason"] == "transport_unavailable"


class _IngestTransport:
    """The fake ingest transport: records the generated SourceIngest request."""

    def __init__(self) -> None:
        self.requests: list[SourceIngestionRequest] = []

    async def accepted_contract(self, connector: str) -> Any:
        from scion_sdk.ingest import AcceptedContract

        from repository_manager.kg_ingest import CONTRACT

        return AcceptedContract(CONTRACT.digest)

    async def source_status(self, connector: str, stream: str) -> Any:
        return SimpleNamespace(
            connector=connector, stream=stream, accepted_checkpoint=None
        )

    async def submit(self, request: SourceIngestionRequest) -> Any:
        self.requests.append(request)
        return SimpleNamespace(
            affected_count=len(request.records),
            relationship_count=len(request.relationships),
        )

    async def store_blob(self, data: bytes) -> str:
        raise AssertionError("this connector's ingestion carries no media")


async def test_repositories_submit_through_source_ingest() -> None:
    transport = _IngestTransport()
    service = KnowledgeIngest(transport, loop=None)
    result = await ingest_repositories(
        [
            {
                "vcs": "gitlab",
                "full_path": "grp/demo",
                "clone_url": "https://example.invalid/grp/demo.git",
                "web_url": "https://example.invalid/grp/demo",
                "default_branch": "main",
                "last_activity_at": "2026-07-01T00:00:00Z",
                "archived": False,
                "head_sha": "",
                "id": 42,
            }
        ],
        ingest=service,
    )
    assert result == {"nodes": 1, "edges": 0}
    # The one submission is the generated SourceIngest request -- the engine's
    # SourceIngest method is the path every listed repository takes.
    request = transport.requests[0]
    assert isinstance(request, SourceIngestionRequest)
    assert request.connector == "repository-manager"
    record = request.records[0]
    assert record.stream == "repository"
    assert record.record_id == "repository:GitRepository:42"
