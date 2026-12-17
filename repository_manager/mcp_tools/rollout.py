"""Version-propagation MCP adapter (RM-RELEASE-R009)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastmcp import FastMCP
from pydantic import Field

from repository_manager.mcp_tools.context import McpToolContext


def _options(
    action: str,
    raise_floor: bool,
    push: bool,
    fetch: bool,
    published: bool,
    only: str | None,
    jobs: int | None,
    workspace: str | None,
) -> dict[str, Any]:
    options: dict[str, Any] = {"published": published}
    if action != "drift":
        options |= {
            "raise_floor": raise_floor,
            "push": push,
            "fetch": fetch,
            "only": tuple(x.strip() for x in (only or "").split(",") if x.strip()),
        }
        options |= {"jobs": jobs} if jobs else {}
    return options | ({"workspace_root": Path(workspace)} if workspace else {})


def register_rollout_tools(
    mcp: FastMCP, *, context: McpToolContext | None = None
) -> None:
    """Register ``rm_rollout``: the same core as ``repository-manager rollout``."""

    del context

    @mcp.tool(tags={"workspace_management", "project_manager"})
    async def rm_rollout(
        action: str = Field(
            description=(
                "'preview' (the plan per dependent, writes nothing), 'apply' (commit, "
                "validate and, with push, push), 'status' (the ledger), 'drift' "
                "(references behind the released version)."
            )
        ),
        package: str = Field(
            default="", description="Package to move, e.g. 'scion-sdk'."
        ),
        version: str = Field(
            default="", description="Version MAJOR.MINOR.PATCH, e.g. '0.17.1'."
        ),
        raise_floor: bool = Field(
            default=False,
            description="Raise the floor in every dependent, even where the range admits it.",
        ),
        push: bool = Field(
            default=False, description="Push validated commits to main. Off by default."
        ),
        only: str | None = Field(
            default=None, description="Comma-separated repo names."
        ),
        jobs: int | None = Field(default=None, description="Bounded parallelism."),
        fetch: bool = Field(
            default=False, description="Fetch remote refs first (moves refs only)."
        ),
        published: bool = Field(
            default=True, description="Read the package index for published releases."
        ),
        manifest: str | None = Field(default=None, description="workspace.yml path."),
        workspace: str | None = Field(
            default=None, description="Workspace root with the checkouts."
        ),
    ) -> dict[str, Any]:
        from repository_manager.rollout import run_rollout_action

        options = _options(
            action, raise_floor, push, fetch, published, only, jobs, workspace
        )
        return await asyncio.to_thread(
            run_rollout_action,
            action,
            package=package,
            version=version,
            manifest_path=Path(manifest) if manifest else None,
            **options,
        )
