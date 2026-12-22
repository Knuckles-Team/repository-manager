"""RM-MATERIALIZE-R001: the materialize MCP tool.

The tool is the second of the row's two adapters: it marshals the approved
proposal and approval documents onto the same shared request core as the CLI
verb and reports the immutable receipt. These tests drive the real tool
through a built MCP server against a real disposable repository, with the
fake ports the service qualification tests use.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client, FastMCP

from repository_manager.mcp_tools.materialization import (
    register_materialization_tools,
)
from tests.materialization.test_service import (
    _approval,
    _make_patch,
    _proposal,
    _repo,
    _service,
)

pytestmark = pytest.mark.spec("RM-MATERIALIZE-R001")

FAR_FUTURE = datetime.now(UTC) + timedelta(days=365)


def _documents(repo: Path, tmp_path: Path) -> tuple[str, str]:
    patch = _make_patch(repo, tmp_path, {"allowed.txt": "changed\n"}, label="mcp")
    proposal = _proposal(repo, patch_text=patch, expires_at=FAR_FUTURE)
    approval = _approval(proposal, issued_at=datetime.now(UTC), expires_at=FAR_FUTURE)
    return proposal.model_dump_json(), approval.model_dump_json()


def _server(service: Any) -> FastMCP:
    mcp = FastMCP("repository-manager-materialization-test")
    register_materialization_tools(mcp, service_factory=lambda context: service)
    return mcp


def _call(server: FastMCP, arguments: dict[str, Any]) -> dict[str, Any]:
    async def run() -> dict[str, Any]:
        async with Client(server) as client:
            result = await client.call_tool(
                "rm_materialize", {**arguments, "confirm": True}
            )
        content = result.structured_content
        assert isinstance(content, dict)
        return content

    return asyncio.run(run())


def test_materialize_tool_returns_the_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path, monkeypatch)
    proposal_text, approval_text = _documents(repo, tmp_path)
    service, _ = _service(repo, gate=lambda path: True)

    payload = _call(
        _server(service),
        {"proposal": proposal_text, "approval": approval_text},
    )

    assert payload["ok"] is True
    assert payload["state"] == "queued"
    assert payload["proposal_id"] == "proposal-1"
    assert payload["queue_accepted"] is True
    assert payload["commit_sha"]


def test_materialize_tool_refuses_an_invalid_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path, monkeypatch)
    service, _ = _service(repo, gate=lambda path: True)

    payload = _call(_server(service), {"proposal": "{}", "approval": "{}"})

    assert payload["ok"] is False
    assert "invalid" in payload["refused"]
