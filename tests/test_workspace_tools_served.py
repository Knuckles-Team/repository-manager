"""The served rm_workspace_checkout and rm_workspace_vcs tools: refusal codes reach the caller."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client, FastMCP

from repository_manager.mcp_tools.workspace_checkout import (
    register_workspace_checkout_tools,
)
from repository_manager.mcp_tools.workspace_vcs import register_workspace_vcs_tools
from repository_manager.workspace_vcs import WorkspaceVcs
from tests import workspace_fixtures as fx

pytestmark = pytest.mark.spec("RM-GOVERNANCE-R040.1")


def _server(tmp_path: Path) -> FastMCP:
    service = fx.make_service(tmp_path, fx.make_repository(tmp_path))
    mcp = FastMCP("workspace-tools")
    register_workspace_checkout_tools(mcp, service_factory=lambda _context: service)
    register_workspace_vcs_tools(
        mcp, vcs_factory=lambda _context: WorkspaceVcs(service, gate=["true"])
    )
    return mcp


async def _call(mcp: FastMCP, tool: str, **arguments: Any) -> tuple[bool, Any]:
    async with Client(mcp) as client:
        result = await client.call_tool(tool, arguments, raise_on_error=False)
    return result.is_error, result.structured_content or result.content[0].text


def test_the_tools_serve_a_lease_and_refusal_codes(tmp_path: Path) -> None:
    mcp = _server(tmp_path)
    allocate = {
        "action": "allocate",
        "tenant": "acme",
        "principal": "alice",
        "repository": "proj",
        "branch": "feat/served",
        "location": "local",
        "idempotency_key": "served-1",
    }
    failed, lease = asyncio.run(_call(mcp, "rm_workspace_checkout", **allocate))
    assert not failed and lease["branch"] == "feat/served"
    failed, text = asyncio.run(
        _call(
            mcp,
            "rm_workspace_checkout",
            action="heartbeat",
            checkout_id=lease["checkout_id"],
            fence_token="wrong",
        )
    )
    assert failed and "WORKSPACE_FORBIDDEN" in text and "wrong" not in text
    failed, text = asyncio.run(
        _call(mcp, "rm_workspace_checkout", **{**allocate, "location": "cloud"})
    )
    assert failed and "WORKSPACE_LOCATION_UNREACHABLE" in text
    failed, status = asyncio.run(
        _call(
            mcp,
            "rm_workspace_vcs",
            action="status",
            checkout_id=lease["checkout_id"],
            fence_token=lease["fence_token"],
        )
    )
    assert not failed and status["files"] == []
    failed, text = asyncio.run(
        _call(
            mcp,
            "rm_workspace_vcs",
            action="stage_hunks",
            checkout_id=lease["checkout_id"],
            fence_token=lease["fence_token"],
            hunk_ids=["0" * 64],
        )
    )
    assert failed and "HUNK_STALE" in text
