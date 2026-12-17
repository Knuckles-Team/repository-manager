"""Materialization MCP adapter (RM-MATERIALIZE-R001).

``rm_proposal_materialize`` is the planned MCP tool of the row: it takes the approved
``ChangeProposal/v1`` and ``ApprovalProof/v1`` documents and drives
:class:`~repository_manager.materialization.service.MaterializationService`
through :func:`repository_manager.materialization.wiring.run_materialize` --
the same core the ``--materialize`` CLI verb marshals onto. The tool reports
the immutable ``MaterializationReceipt/v1``: QUEUED means the merge queue
accepted the candidate (never that it landed), REFUSED names the stable error
code, and PENDING/UNCERTAIN_DELIVERY means a dependency was unavailable and
the request stays pending (RM-MATERIALIZE-R007). The tool writes Git through
the service only, so it carries no read-only hint.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field
from scion_sdk.mcp.concurrency import run_blocking

from repository_manager.mcp_tools.context import McpToolContext

_WRITE = ToolAnnotations.model_validate(
    {
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": True,
    }
)

#: An injected factory returning the caller's pre-composed service.
ServiceFactory = Callable[[McpToolContext | None], Any]


def register_materialization_tools(
    mcp: FastMCP,
    *,
    context: McpToolContext | None = None,
    service_factory: ServiceFactory | None = None,
) -> None:
    """Register the ``rm_proposal_materialize`` tool (R001)."""

    @mcp.tool(tags={"materialization"}, annotations=_WRITE)
    async def rm_proposal_materialize(
        proposal: str = Field(
            description=(
                "ChangeProposal/v1 contract JSON: the reviewer-approved, "
                "bounded patch against the exact approved base commit."
            )
        ),
        approval: str = Field(
            description=(
                "ApprovalProof/v1 contract JSON: the signed evidence that "
                "this exact proposal was approved."
            )
        ),
        idempotency_key: str = Field(
            default="",
            description=(
                "Stable key for replay safety; defaults to the proposal id. "
                "A replay of the same key returns the recorded receipt."
            ),
        ),
        path: str | None = Field(
            default=None,
            description=(
                "A working tree of the target repository; defaults to the "
                "server's workspace."
            ),
        ),
    ) -> dict[str, Any]:
        """Materialize one approved proposal into a queued Git candidate.

        Verifies the approval binding, creates an isolated worktree at the
        approved base, applies only the approved paths, runs the declared
        gates, commits with the approved attribution, and submits the result
        to the existing merge queue -- reporting QUEUED, never merged. Returns
        the immutable materialization receipt.
        """
        from repository_manager.materialization.models import MaterializationState
        from repository_manager.materialization.wiring import run_materialize

        document: dict[str, Any] = {"proposal": proposal, "approval": approval}
        if idempotency_key:
            document["idempotency_key"] = idempotency_key
        try:
            if service_factory is not None:
                receipt = await run_blocking(
                    run_materialize, document, service=service_factory(context)
                )
            else:
                git = (
                    context.get_git_instance(path=path) if context is not None else None
                )
                receipt = await run_blocking(run_materialize, document, git=git)
        except ValueError as exc:
            return {
                "ok": False,
                "refused": "the materialization request is invalid",
                "detail": str(exc),
            }
        refused = receipt.state is MaterializationState.REFUSED
        return {"ok": not refused, **receipt.model_dump(mode="json")}

    return None
