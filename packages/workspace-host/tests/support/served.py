"""Build the served connector in process."""

from __future__ import annotations

import asyncio
from typing import Any

import psutil
from scion_sdk import connector as sdk_connector


def tools() -> tuple[Any, dict[str, Any]]:
    """``(server, {name: tool})`` of the connector built over stdio flags."""
    _, server = sdk_connector.build_server(
        "glebe_connector", command_args=["--transport", "stdio"]
    )

    async def listing() -> dict[str, Any]:
        return {t.name: t for t in await server.list_tools(run_middleware=False)}

    return server, asyncio.run(listing())


def listening_ports() -> set[int]:
    """The ports this process listens on."""
    connections = psutil.Process().net_connections(kind="inet")
    return {c.laddr.port for c in connections if c.status == psutil.CONN_LISTEN}
