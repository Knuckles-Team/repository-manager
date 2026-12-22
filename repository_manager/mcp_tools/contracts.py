"""Stable action sets for the condensed Repository Manager MCP surface."""

RM_GIT_ACTIONS = (
    "clone",
    "enumerate",
    "pull",
    "push",
    "add",
    "commit",
    "pre_commit",
    "commit_code",
    "status",
    "cancel",
)

RM_WORKSPACE_ACTIONS = (
    "fleet_evidence_check",
    "list",
    "list_branches",
    "setup",
    "template",
    "save",
)

RM_WORKTREE_ACTIONS = (
    "add",
    "list",
    "remove",
    "merge",
    "sync",
    "prune",
    "bulk_add",
    "audit",
    "prune_merged",
    "reset_branch",
)

RM_MERGE_QUEUE_ACTIONS = (
    "enqueue",
    "status",
    "withdraw",
    "run",
    "config",
    "pause",
    "resume",
)

RM_BUILD_ACTIONS = (
    "request",
    "status",
    "artifacts",
    "explain",
    "gc",
)

RM_PROJECTS_ACTIONS = (
    "install",
    "build",
    "validate",
    "validate_status",
)

RM_GATES_ACTIONS = (
    "run",
    "status",
    "explain",
    "profile",
    "retest",
    # Configuration actions: they answer questions ABOUT the gates rather than
    # executing them, but a reader asking "why is this gate slow" or "can it
    # stop early" should not have to discover they live on a different tool.
    "audit_fail_fast",
    "xdist_plan",
    "xdist_apply",
    "phase_direction",
    "phase_direction_here",
)

RM_DOCS_READINESS_ACTIONS = (
    "preview",
    "apply",
    "verify",
)
