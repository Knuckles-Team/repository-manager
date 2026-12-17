"""MCP adapter of ``rm_workspace_checkout`` (RM-GOVERNANCE-R040.1).

Marshals the request to :mod:`repository_manager.workspace_checkout` and serves its typed
refusals as ``CODE: detail`` tool errors, so a workspace host reads the code from the
error text. The adapter holds no lane, git or queue logic.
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
from repository_manager.workspace_checkout import (
    TTL_DEFAULT,
    AllocateRequest,
    WorkspaceCheckouts,
)
from repository_manager.workspace_refusal import WorkspaceRefusal

ACTIONS = ("allocate", "heartbeat", "release")
_ANNOTATIONS = ToolAnnotations.model_validate(
    {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True}
)

#: Builds the service the tool drives; tests and deployments bind their own.
ServiceFactory = Callable[[McpToolContext | None], WorkspaceCheckouts]


def default_service(context: McpToolContext | None) -> WorkspaceCheckouts:
    """The service over the server's git instance and the host's lane registry."""
    from repository_manager.merge_queue import _default_lane_registry

    git = context.get_git_instance() if context is not None else None
    return WorkspaceCheckouts(git, _default_lane_registry())


def run_action(service: WorkspaceCheckouts, action: str, args: dict[str, Any]) -> Any:
    """Dispatch one validated action; a refusal becomes a ``ToolError``."""
    try:
        if action == "allocate":
            return service.allocate(AllocateRequest(**args["allocate"]))
        if action == "heartbeat":
            return service.heartbeat(
                args["checkout_id"], args["fence_token"], args["tenant"]
            )
        return service.release(args["checkout_id"], args["fence_token"], args["tenant"])
    except WorkspaceRefusal as refusal:
        raise ToolError(str(refusal)) from None


def register_workspace_checkout_tools(
    mcp: FastMCP,
    *,
    context: McpToolContext | None = None,
    service_factory: ServiceFactory | None = None,
) -> None:
    """Register ``rm_workspace_checkout`` beside ``rm_lane``."""
    make = service_factory or default_service

    @mcp.tool(tags={"workspace_checkout"}, annotations=_ANNOTATIONS)
    async def rm_workspace_checkout(
        action: str = Field(
            description="Action: 'allocate' (lease an isolated checkout), 'heartbeat' (extend the lease) or 'release' (end the lease; a merged clean checkout is removed)."
        ),
        tenant: str | None = Field(
            default=None, description="The tenant; required for 'allocate'."
        ),
        principal: str | None = Field(
            default=None, description="The acting principal; required for 'allocate'."
        ),
        repository: str | None = Field(
            default=None, description="Repository name; required for 'allocate'."
        ),
        branch: str | None = Field(
            default=None, description="Branch to check out; required for 'allocate'."
        ),
        base: str = Field(default="main", description="Base of a new branch."),
        location: str = Field(
            default="local",
            description="Location kind: local, remote, container or cloud.",
        ),
        lease_ttl_s: int = Field(
            default=TTL_DEFAULT, description="Lease length in seconds, 60 to 86400."
        ),
        idempotency_key: str | None = Field(
            default=None,
            description="At most 128 characters; a repeat returns the same checkout.",
        ),
        checkout_id: str | None = Field(
            default=None, description="Checkout id for 'heartbeat' and 'release'."
        ),
        fence_token: str | None = Field(
            default=None,
            description="Bearer fence token of the checkout for 'heartbeat' and 'release'.",
        ),
    ) -> dict[str, Any]:
        """Lease, keep alive and release the isolated checkout of a workspace host.

        A thin composition of the lane registry and the worktree manager. The answer holds
        paths, ids and times; the fence token is a bearer credential and is never logged.
        """
        resolved = resolve_action(action, ACTIONS, service="repository-manager")
        if isinstance(resolved, dict):
            return resolved
        service = make(context)
        args: dict[str, Any] = {
            "allocate": {
                "tenant": tenant or "",
                "principal": principal or "",
                "repository": repository or "",
                "branch": branch or "",
                "base": base,
                "location": location,
                "lease_ttl_s": lease_ttl_s,
                "idempotency_key": idempotency_key or "",
            },
            "checkout_id": checkout_id or "",
            "fence_token": fence_token or "",
            "tenant": tenant,
        }
        return await run_blocking(run_action, service, resolved, args)
