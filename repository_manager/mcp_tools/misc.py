"""Miscellaneous Repository Manager MCP adapters."""

from __future__ import annotations

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

from repository_manager.mcp_tools.context import McpToolContext


def register_misc_tools(mcp: FastMCP, *, context: McpToolContext | None = None) -> None:
    """Register the health probe adapter."""

    async def health_check(request: Request) -> JSONResponse:
        del request
        return JSONResponse({"status": "OK"})
