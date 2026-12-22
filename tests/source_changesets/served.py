"""Build a FastMCP server with the source tools over a recorded engine."""

from __future__ import annotations

from fastmcp import Client, FastMCP

from repository_manager.mcp_tools.source import register_source_tools


def server(engine) -> FastMCP:
    mcp = FastMCP("rm-source-test")
    register_source_tools(mcp, transport_factory=lambda: engine)
    return mcp


def confirmation(listed, tool: str) -> dict[str, bool]:
    schema = next(t.input_schema for t in listed if t.name == tool)
    return {"confirm": True} if "confirm" in schema["properties"] else {}


async def call(engine, tool: str, **arguments):
    """Call one tool; a change is confirmed, as an unattended client does."""
    async with Client(server(engine)) as client:
        arguments |= confirmation(await client.list_tools(), tool)
        result = await client.call_tool(tool, arguments, raise_on_error=False)
    return result.structured_content or result.data


async def tools(engine):
    async with Client(server(engine)) as client:
        return {t.name: t for t in await client.list_tools()}
