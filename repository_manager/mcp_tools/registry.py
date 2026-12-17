"""Deterministic MCP adapter registry.

The order is part of the adapter contract: ``register_tool_surface`` applies
the per-domain environment toggles in this order and the parity tests snapshot
the resulting condensed catalog.  New development tools should add a new
registrar here rather than editing ``mcp_server.py``.
"""

from __future__ import annotations

from typing import Any

from scion_sdk.config import setting

from repository_manager.mcp_tools.context import from_server


def register_git_operations_tools(mcp: Any) -> None:
    from repository_manager.mcp_tools.git import (
        register_git_operations_tools as register,
    )

    register(mcp, context=from_server())


def register_misc_tools(mcp: Any) -> None:
    from repository_manager.mcp_tools.misc import register_misc_tools as register

    register(mcp, context=from_server())


def register_project_management_tools(mcp: Any) -> None:
    """Register the stable project-management domain in legacy order.

    ``PROJECT_MANAGEMENTTOOL`` (read by ``register_tool_surface`` at the
    ``MCP_TOOL_REGISTRY`` entry below) remains the group's overall kill
    switch. Each member registrar ALSO reads its own ``<TAG>TOOL`` toggle
    here, default ``True``, so disabling one (e.g. ``BUILDTOOL=False``)
    narrows the group without another env var flipping to a no-op default
    that ``check_env_var_drift.py`` would otherwise call undocumented dead
    config -- the fleet convention (see ``systems-manager``,
    ``container-manager-mcp``) is that every ``register_<tag>_tools``
    function is independently toggleable, not merely name-shaped like one.
    """
    from repository_manager.mcp_tools.build import register_build_tools
    from repository_manager.mcp_tools.docs_readiness import (
        register_docs_readiness_tools,
    )
    from repository_manager.mcp_tools.gates import register_gates_tools
    from repository_manager.mcp_tools.lane import register_lane_tools
    from repository_manager.mcp_tools.merge_queue import register_merge_queue_tools
    from repository_manager.mcp_tools.projects import register_project_tools
    from repository_manager.mcp_tools.rollout import register_rollout_tools
    from repository_manager.mcp_tools.worktree import register_worktree_tools

    context = from_server()
    if setting("LANETOOL", True):
        register_lane_tools(mcp, context=context)
    if setting("WORKTREETOOL", True):
        register_worktree_tools(mcp, context=context)
    if setting("MERGE_QUEUETOOL", True):
        register_merge_queue_tools(mcp, context=context)
    if setting("BUILDTOOL", True):
        register_build_tools(mcp, context=context)
    if setting("PROJECTTOOL", True):
        register_project_tools(mcp, context=context)
        register_docs_readiness_tools(mcp, context=context)
    if setting("GATESTOOL", True):
        register_gates_tools(mcp, context=context)
    if setting("ROLLOUTTOOL", True):
        register_rollout_tools(mcp, context=context)


def register_development_surfaces_tools(mcp: Any) -> None:
    """Register RMDD-20's newest exposed development surfaces.

    A dedicated registrar (rather than folding into
    ``register_project_management_tools``) so the lane RMDD-20 exposes
    (RMDD-15 remote execution) lands as one deterministic, independently
    toggleable entry -- realized the same way as
    ``register_project_management_tools`` above: the group's overall
    ``DEVELOPMENT_SURFACESTOOL`` kill switch plus the member's own
    ``<TAG>TOOL``, default ``True``.
    """
    from repository_manager.mcp_tools.remote_workers import (
        register_remote_workers_tools,
    )

    context = from_server()
    if setting("REMOTE_WORKERSTOOL", True):
        register_remote_workers_tools(mcp, context=context)


def register_source_changeset_tools(mcp: Any) -> None:
    from repository_manager.mcp_tools.source import register_source_tools

    register_source_tools(mcp, context=from_server())


def register_repository_index_surface(mcp: Any) -> None:
    from repository_manager.mcp_tools.repository_index import (
        register_repository_index_tools as register,
    )

    register(mcp, context=from_server())


def register_repository_hydrate_surface(mcp: Any) -> None:
    from repository_manager.mcp_tools.repository_hydrate import (
        register_repository_hydrate_tools as register,
    )

    register(mcp, context=from_server())


def register_code_reads_surface(mcp: Any) -> None:
    from repository_manager.mcp_tools.code_reads import (
        register_code_read_tools as register,
    )

    register(mcp, context=from_server())


def register_materialization_surface(mcp: Any) -> None:
    from repository_manager.mcp_tools.materialization import (
        register_materialization_tools as register,
    )

    register(mcp, context=from_server())


def register_workspace_checkout_surface(mcp: Any) -> None:
    from repository_manager.mcp_tools.workspace_checkout import (
        register_workspace_checkout_tools as register,
    )

    register(mcp, context=from_server())


def register_workspace_vcs_surface(mcp: Any) -> None:
    from repository_manager.mcp_tools.workspace_vcs import (
        register_workspace_vcs_tools as register,
    )

    register(mcp, context=from_server())


def register_workspace_management_tools(mcp: Any) -> None:
    from repository_manager.mcp_tools.workspace import (
        register_workspace_management_tools as register,
    )

    register(mcp, context=from_server())


MCP_TOOL_REGISTRY: tuple[tuple[str, str, Any], ...] = (
    ("git_operations", "GIT_OPERATIONSTOOL", register_git_operations_tools),
    ("misc", "MISCTOOL", register_misc_tools),
    ("project_management", "PROJECT_MANAGEMENTTOOL", register_project_management_tools),
    (
        "workspace_management",
        "WORKSPACE_MANAGEMENTTOOL",
        register_workspace_management_tools,
    ),
    (
        "development_surfaces",
        "DEVELOPMENT_SURFACESTOOL",
        register_development_surfaces_tools,
    ),
    ("source_changesets", "SOURCE_CHANGESETSTOOL", register_source_changeset_tools),
    ("repository_index", "REPOSITORY_INDEXTOOL", register_repository_index_surface),
    (
        "repository_hydrate",
        "REPOSITORY_HYDRATETOOL",
        register_repository_hydrate_surface,
    ),
    (
        "workspace_checkout",
        "WORKSPACE_CHECKOUTTOOL",
        register_workspace_checkout_surface,
    ),
    ("workspace_vcs", "WORKSPACE_VCSTOOL", register_workspace_vcs_surface),
    ("code_reads", "CODEREADSTOOL", register_code_reads_surface),
    ("materialization", "MATERIALIZATIONTOOL", register_materialization_surface),
)


def extend_registry(
    *entries: tuple[str, str, Any],
) -> tuple[tuple[str, str, Any], ...]:
    """Return a deterministic registry with additional adapter entries.

    Future MCP domains should compose their registrar into this seam rather
    than modifying ``mcp_server.py`` or relying on module-name discovery.  The
    built-in order and environment gates remain unchanged; callers own the
    ordering of their appended entries and can pass the result to
    ``register_tool_surface(tool_registry=...)``.
    """

    return MCP_TOOL_REGISTRY + tuple(entries)
