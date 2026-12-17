"""CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R002: the served index tool.

Drives the real ``rm_repository_index`` tool through a built MCP server against a
disposable fixture repository: the first run indexes every tracked file, a
second run after two edits lists those two files only, and a third unchanged
run returns no pages at all (SC-002). The result's ``index_page`` is also fed
through the SDK's own ``accept_index_page`` — the exact consumer the worker
(SCION-SOURCE-INGEST-R004.15) uses — proving the page and the state it leaves
are valid on the worker's side of the seam.
"""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client, FastMCP
from scion_sdk.repository import accept_index_page

from repository_manager.mcp_tools.repository_index import (
    register_repository_index_tools,
)

pytestmark = pytest.mark.spec("CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R002")


def _git(args: list[str], cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True)


def _server() -> FastMCP:
    mcp = FastMCP("repository-manager-index-test")
    register_repository_index_tools(mcp)
    return mcp


def _fixture_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "fixture"
    repo.mkdir()
    _git(["init", "-q", "-b", "main"], repo)
    _git(["config", "user.email", "index@test"], repo)
    _git(["config", "user.name", "index"], repo)
    for name, body in {
        "a.py": "def alpha():\n    return 1\n",
        "b.py": "def beta():\n    return 2\n",
        "c.py": "def gamma():\n    return 3\n",
        "notes.txt": "readme\n",
    }.items():
        (repo / name).write_text(body)
    _git(["add", "-A"], repo)
    _git(["commit", "-q", "-m", "base"], repo)
    return repo


def _call(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    async def run() -> dict[str, Any]:
        async with Client(_server()) as client:
            result = await client.call_tool(tool, arguments)
        content = result.structured_content
        assert isinstance(content, dict)
        return content

    return asyncio.run(run())


def test_tool_returns_changed_files_only(tmp_path: Path) -> None:
    repo = _fixture_repo(tmp_path)

    first = _call(
        "rm_repository_index",
        {"repository": "fixture", "repo_path": str(repo)},
    )
    assert first["status"] == "ok"
    assert first["changed_files"] == ["a.py", "b.py", "c.py", "notes.txt"]

    (repo / "a.py").write_text("def alpha():\n    return 11\n")
    (repo / "b.py").write_text("def beta():\n    return 22\n")

    second = _call(
        "rm_repository_index",
        {
            "repository": "fixture",
            "repo_path": str(repo),
            "index_state": first["index_state"],
        },
    )
    assert second["status"] == "ok"
    assert second["changed_files"] == ["a.py", "b.py"]
    assert second["removed_files"] == []

    # SC-002: an unchanged repository yields no pages at all.
    third = _call(
        "rm_repository_index",
        {
            "repository": "fixture",
            "repo_path": str(repo),
            "index_state": second["index_state"],
        },
    )
    assert third["changed_files"] == []
    assert third["removed_files"] == []

    # The worker side of the seam accepts the page and the state grows.
    state = accept_index_page(third["index_page"], None)
    assert state.sequence == 3
    assert state.semantic_mode == "syntax"


def test_tool_refuses_an_unsupported_language(tmp_path: Path) -> None:
    repo = tmp_path / "docs-only"
    repo.mkdir()
    _git(["init", "-q", "-b", "main"], repo)
    _git(["config", "user.email", "index@test"], repo)
    _git(["config", "user.name", "index"], repo)
    (repo / "guide.md").write_text("# guide\n")
    _git(["add", "-A"], repo)
    _git(["commit", "-q", "-m", "base"], repo)

    result = _call(
        "rm_repository_index",
        {"repository": "docs-only", "repo_path": str(repo)},
    )
    assert result["status"] == "refused"
    assert result["reason"] == "unsupported_language"


def test_tool_refuses_an_invalid_type_mode(tmp_path: Path) -> None:
    repo = _fixture_repo(tmp_path)

    result = _call(
        "rm_repository_index",
        {
            "repository": "fixture",
            "repo_path": str(repo),
            "semantic_mode": "semantic",
        },
    )
    assert result["status"] == "refused"
    assert result["reason"] == "invalid_type_mode"


def test_tool_refuses_a_state_from_another_repository(tmp_path: Path) -> None:
    repo = _fixture_repo(tmp_path)
    first = _call(
        "rm_repository_index",
        {"repository": "fixture", "repo_path": str(repo)},
    )

    result = _call(
        "rm_repository_index",
        {
            "repository": "other",
            "repo_path": str(repo),
            "index_state": first["index_state"],
        },
    )
    assert result["status"] == "refused"
    assert result["reason"] == "invalid_index_state"
