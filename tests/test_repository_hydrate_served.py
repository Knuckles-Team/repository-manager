"""CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R003: the served hydration tool.

Drives the real ``rm_repository_hydrate`` tool through a built MCP server
against a disposable fixture repository, with a recorded engine standing in
for the graph service: the tool must build the SDK local Git provider, pin the
requested ref, and page every file into the engine through
``index_repository_snapshot`` -- the sole hydration path. The manifest digest
the tool reports is read back from what the engine accepted.
"""

from __future__ import annotations

import asyncio
import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client, FastMCP
from medulla.generated.index_repository import IndexFileOutcome

from repository_manager.mcp_tools.repository_hydrate import (
    register_repository_hydrate_tools,
)

pytestmark = pytest.mark.spec("CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R003")


def _git(args: list[str], cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True)


def _fixture_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "fixture"
    repo.mkdir(parents=True)
    _git(["init", "-q", "-b", "main"], repo)
    _git(["config", "user.email", "hydrate@test"], repo)
    _git(["config", "user.name", "hydrate"], repo)
    (repo / "a.py").write_text("def alpha():\n    return 1\n")
    (repo / "pkg").mkdir()
    (repo / "pkg" / "b.py").write_text("def beta():\n    return 2\n")
    _git(["add", "-A"], repo)
    _git(["commit", "-q", "-m", "base"], repo)
    return repo


def _digest(content: bytes) -> str:
    return f"sha256:{hashlib.sha256(content).hexdigest()}"


def _outcome(path: str, content: bytes) -> IndexFileOutcome:
    """The engine's own outcome model; the wire keeps the field name `status`."""
    return IndexFileOutcome.model_validate(
        {
            "file_path": path,
            "status": "success",
            "content_digest": _digest(content),
            "parser_capability_digest": "sha256:" + "c" * 64,
            "diagnostics": [],
        }
    )


@dataclass
class _Result:
    file_outcomes: list[IndexFileOutcome]


class _RecordedEngine:
    """The engine's graph face: records every accepted batch, answers like EG."""

    def __init__(self) -> None:
        self.batches: list[list[tuple[str, bytes]]] = []

        graph = self

        class _Graph:
            async def index_repository(self, files: list[tuple[str, bytes]]) -> _Result:
                graph.batches.append(files)
                return _Result(
                    [
                        _outcome(path, content)
                        for path, content in files
                    ]
                )

        self.graph = _Graph()


def _server(engine: _RecordedEngine) -> FastMCP:
    async def client_factory() -> _RecordedEngine:
        return engine

    mcp = FastMCP("repository-manager-hydrate-test")
    register_repository_hydrate_tools(mcp, client_factory=client_factory)
    return mcp


def _call(engine: _RecordedEngine, arguments: dict[str, Any]) -> dict[str, Any]:
    async def run() -> dict[str, Any]:
        async with Client(_server(engine)) as client:
            result = await client.call_tool("rm_repository_hydrate", arguments)
        content = result.structured_content
        assert isinstance(content, dict)
        return content

    return asyncio.run(run())


def test_hydrate_indexes_a_fixture_repository_through_arbora(
    tmp_path: Path,
) -> None:
    repo = _fixture_repo(tmp_path)
    engine = _RecordedEngine()

    result = _call(engine, {"repository_id": str(repo), "ref": "main"})

    assert result["status"] == "ok"
    assert result["repository_id"] == str(repo)
    assert result["ref"] == "main"
    assert result["files"] == 2
    assert result["batch_count"] >= 1
    assert result["manifest_digest"].startswith("sha256:")
    assert result["revision"]["provider"] == "local-git"
    assert result["revision"]["repository_id"] == str(repo)

    # The engine accepted exactly the fixture's files, with their bytes.
    accepted = {path: content for batch in engine.batches for path, content in batch}
    assert accepted == {
        "a.py": b"def alpha():\n    return 1\n",
        "pkg/b.py": b"def beta():\n    return 2\n",
    }

    # The manifest digest is the SDK receipt's canonical fingerprint: a
    # lowercase SHA-256 over the revision, file and tombstone evidence.
    digest = result["manifest_digest"].removeprefix("sha256:")
    assert len(digest) == 64 and all(char in "0123456789abcdef" for char in digest)


def test_hydrate_refuses_an_unregistered_repository(tmp_path: Path) -> None:
    result = _call(
        _RecordedEngine(),
        {"repository_id": str(tmp_path / "nowhere"), "ref": "main"},
    )
    assert result["status"] == "refused"
    assert result["reason"] == "REPOSITORY_UNKNOWN"


def test_hydrate_refuses_an_unresolved_ref(tmp_path: Path) -> None:
    repo = _fixture_repo(tmp_path / "refcase")
    result = _call(
        _RecordedEngine(),
        {"repository_id": str(repo), "ref": "no-such-branch"},
    )
    assert result["status"] == "refused"
    assert result["reason"] == "REF_UNRESOLVED"


def test_hydrate_hydrates_a_detached_commit(tmp_path: Path) -> None:
    repo = _fixture_repo(tmp_path / "detached")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    engine = _RecordedEngine()
    result = _call(engine, {"repository_id": str(repo), "ref": head})
    assert result["status"] == "ok"
    assert result["revision"]["revision_id"] == head
