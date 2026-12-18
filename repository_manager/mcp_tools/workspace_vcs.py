"""MCP adapter of ``rm_workspace_vcs`` (RM-GOVERNANCE-R040.2).

Marshals the request to :mod:`repository_manager.workspace_vcs` and serves its typed
refusals as ``CODE: detail`` tool errors. It holds no git, commit or queue logic.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field
from scion_sdk.mcp.action_dispatch import resolve_action
from scion_sdk.mcp.concurrency import run_blocking

from repository_manager.mcp_tools.context import McpToolContext
from repository_manager.mcp_tools.workspace_checkout import default_service
from repository_manager.workspace_refusal import WorkspaceRefusal
from repository_manager.workspace_vcs import WorkspaceVcs

ACTIONS = (
    "status",
    "stage_hunks",
    "unstage_hunks",
    "commit",
    "branch",
    "switch",
    "push",
)
_ANNOTATIONS = ToolAnnotations.model_validate(
    {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False}
)

#: Builds the service the tool drives; tests and deployments bind their own.
VcsFactory = Callable[[McpToolContext | None], WorkspaceVcs]


def default_vcs(context: McpToolContext | None) -> WorkspaceVcs:
    """The version control service over the default checkout service."""
    return WorkspaceVcs(default_service(context))


def run_action(vcs: WorkspaceVcs, action: str, a: dict[str, Any]) -> Any:
    """Dispatch one validated action; a refusal becomes a ``ToolError``."""
    who = (a["checkout_id"], a["fence_token"])
    calls: dict[str, Callable[[], Any]] = {
        "status": lambda: vcs.status(*who, a["tenant"]),
        "stage_hunks": lambda: vcs.stage_hunks(
            *who, a["hunk_ids"], a["paths"], a["tenant"]
        ),
        "unstage_hunks": lambda: vcs.unstage_hunks(
            *who, a["hunk_ids"], a["paths"], a["tenant"]
        ),
        "commit": lambda: vcs.commit(
            *who,
            a["paths"],
            a["message"],
            a["tenant"],
            a["approval_ref"],
            a["changeset_digest"],
        ),
        "branch": lambda: vcs.branch(*who, a["name"], a["tenant"]),
        "switch": lambda: vcs.switch(*who, a["name"], a["tenant"]),
        "push": lambda: vcs.push(
            *who, a["name"], a["tenant"], a["approval_ref"], a["changeset_digest"]
        ),
    }
    try:
        return calls[action]()
    except WorkspaceRefusal as refusal:
        raise ToolError(str(refusal)) from None


def register_workspace_vcs_tools(
    mcp: FastMCP,
    *,
    context: McpToolContext | None = None,
    vcs_factory: VcsFactory | None = None,
) -> None:
    """Register ``rm_workspace_vcs`` beside ``rm_git``."""
    make = vcs_factory or default_vcs

    @mcp.tool(tags={"workspace_vcs"}, annotations=_ANNOTATIONS)
    async def rm_workspace_vcs(
        action: str = Field(
            description="Action: 'status', 'stage_hunks', 'unstage_hunks', 'commit', 'branch', 'switch' or 'push' (offers the branch to the merge queue)."
        ),
        checkout_id: str = Field(
            description="The checkout id from rm_workspace_checkout."
        ),
        fence_token: str = Field(
            description="Bearer fence token of the checkout; never logged."
        ),
        tenant: str | None = Field(
            default=None, description="The tenant; a foreign checkout is not found."
        ),
        hunk_ids: list[str] | None = Field(
            default=None, description="Hunk ids for 'stage_hunks' and 'unstage_hunks'."
        ),
        paths: list[str] | None = Field(
            default=None,
            description="Whole paths for staging, or the reviewed paths of 'commit'.",
        ),
        message: str | None = Field(default=None, description="Commit message."),
        name: str | None = Field(
            default=None, description="Branch name for 'branch', 'switch' and 'push'."
        ),
        approval_ref: str | None = Field(
            default=None,
            description="The approval proof of 'commit' and 'push': bound to this call, redeemed once.",
        ),
        changeset_digest: str | None = Field(
            default=None,
            description="The digest the reviewer saw: 'changeset_digest' of status for 'commit', 'head_digest' for 'push'.",
        ),
    ) -> dict[str, Any]:
        """Stage hunks, commit reviewed paths and promote through the merge queue.

        Every action needs the lane fence token. 'push' never runs git push: it offers the
        branch to the merge queue and returns the candidate id.
        """
        resolved = resolve_action(action, ACTIONS, service="repository-manager")
        if isinstance(resolved, dict):
            return resolved
        args = {
            "checkout_id": checkout_id,
            "fence_token": fence_token,
            "tenant": tenant,
            "hunk_ids": hunk_ids or [],
            "paths": paths or [],
            "message": message or "",
            "name": name or "",
            "approval_ref": approval_ref or "",
            "changeset_digest": changeset_digest or "",
        }
        return await run_blocking(run_action, make(context), resolved, args)
