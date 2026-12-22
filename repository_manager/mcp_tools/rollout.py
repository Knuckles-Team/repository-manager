"""Version-propagation MCP adapter (RM-RELEASE-R009)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastmcp import Context, FastMCP
from pydantic import Field

from repository_manager.mcp_tools.context import McpToolContext
from repository_manager.rollout import ROLLOUT_ACTIONS
from repository_manager.tool_effects import CONFIRM_DESCRIPTION, action_effects


def _engine_options(given: dict[str, Any]) -> dict[str, Any]:
    keys = ("raise_floor", "push", "fetch", "ecosystem", "step", "repo")
    only = tuple(x.strip() for x in (given["only"] or "").split(",") if x.strip())
    jobs = {"jobs": given["jobs"]} if given["jobs"] else {}
    return {k: given[k] for k in keys} | {"only": only} | jobs


def _options(action: str, given: dict[str, Any]) -> dict[str, Any]:
    """The engine options of one call; ``drift`` takes only what it reads."""

    options: dict[str, Any] = {"published": given["published"]}
    if action != "drift":
        options |= _engine_options(given)
    workspace = given["workspace"]
    return options | ({"workspace_root": Path(workspace)} if workspace else {})


def register_rollout_tools(
    mcp: FastMCP, *, context: McpToolContext | None = None
) -> None:
    """Register ``rm_rollout``: the same core as ``repository-manager rollout``."""

    del context

    @mcp.tool(tags={"workspace_management", "project_manager"})
    @action_effects(
        ROLLOUT_ACTIONS,
        reads=(
            "preview",
            "status",
            "drift",
        ),
    )
    async def rm_rollout(
        action: str = Field(
            description=(
                "'preview' (the plan per dependent, writes nothing), 'apply' (commit, "
                "validate and, with push, push), 'status' (the ledger), 'drift' "
                "(references behind the released version), 'step' (one step of one repository)."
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
        step: str = Field(
            default="",
            description="With action 'step': commit, validate, publish, push, release or image.",
        ),
        repo: str = Field(
            default="", description="With action 'step': the repository."
        ),
        ecosystem: str = Field(
            default="python", description="'python', 'rust' or 'node'."
        ),
        fetch: bool = Field(
            default=False,
            description=(
                "Fetch first. This updates the remote-tracking refs of the checkouts, "
                "also for a preview; it changes no branch and no file."
            ),
        ),
        published: bool = Field(
            default=True, description="Read the package index for published releases."
        ),
        manifest: str | None = Field(default=None, description="workspace.yml path."),
        workspace: str | None = Field(
            default=None, description="Workspace root with the checkouts."
        ),
        confirm: bool = Field(default=False, description=CONFIRM_DESCRIPTION),
        ctx: Context | None = Field(
            default=None, description="MCP context for the confirmation"
        ),
    ) -> dict[str, Any]:
        from repository_manager.rollout import run_rollout_action

        options = _options(action, locals())
        return await asyncio.to_thread(
            run_rollout_action,
            action,
            package=package,
            version=version,
            manifest_path=Path(manifest) if manifest else None,
            **options,
        )
