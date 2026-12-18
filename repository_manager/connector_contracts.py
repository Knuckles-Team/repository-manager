"""Surface contracts: tool use, links, data locations and business roles."""

from scion_sdk.surface_contracts import (
    BusinessRole,
    DataLocation,
    Refusal,
    SurfaceLink,
    ToolStep,
    ToolUseContract,
)

CONTRACTS = (
    ToolUseContract(
        task="develop-source-through-changesets",
        description="Read, commit, land and revert source as engine changesets, and import git history.",
        steps=(
            ToolStep(
                tool="rm_source_tree",
                params=("repository_id", "ref", "path_prefix"),
                result=("entries",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_source_blob",
                params=("repository_id", "ref", "path"),
                result=("content_base64",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_source_diff",
                params=("repository_id", "ref", "base_ref"),
                result=("entries",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_source_history",
                params=("repository_id", "ref"),
                result=("entries",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_source_blame",
                params=("repository_id", "ref", "path"),
                result=("lines",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_source_commit",
                params=(
                    "repository_id",
                    "branch",
                    "base_revision",
                    "message",
                    "changes",
                ),
                result=("revision",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_source_land",
                params=("repository_id", "branch", "target"),
                result=("revision",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_source_revert",
                params=("repository_id", "branch", "revision"),
                result=("revision",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_source_import",
                params=("repository_id", "repo_path"),
                result=("changesets",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_source_wave_step",
                params=("wave", "repository_id", "repo_path", "entry_criteria"),
                result=("primary",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="enumerate-and-ingest-repositories",
        description="Enumerate remote repositories of a forge and ingest them into the knowledge graph.",
        steps=(
            ToolStep(
                tool="rm_git_enumerate",
                params=("command", "path", "projects", "max_repos"),
                result=("repositories",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_workspace_list",
                params=("yml_path",),
                result=("projects",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="clone-repositories",
        description="Clone one repository or a set of workspace projects and read their status.",
        steps=(
            ToolStep(
                tool="rm_git_clone_repository",
                params=("url", "target_path"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_git_clone",
                params=(
                    "command",
                    "path",
                    "threads",
                    "projects",
                    "message",
                    "run_precommit",
                    "job_id",
                    "summary",
                ),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_git_status",
                params=(
                    "command",
                    "path",
                    "threads",
                    "projects",
                    "message",
                    "run_precommit",
                    "job_id",
                    "summary",
                ),
                result=("status", "jobs"),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="sync-repositories",
        description="Pull one project or a set of projects and read the outcome.",
        steps=(
            ToolStep(
                tool="rm_git_pull",
                params=(
                    "command",
                    "path",
                    "threads",
                    "projects",
                    "message",
                    "run_precommit",
                    "job_id",
                    "summary",
                ),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_git_status",
                params=(
                    "command",
                    "path",
                    "threads",
                    "projects",
                    "message",
                    "run_precommit",
                    "job_id",
                    "summary",
                ),
                result=("status", "jobs"),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="bulk-commit-and-push",
        description="Stage, gate, commit and push many projects as a tracked job, then poll or cancel it.",
        steps=(
            ToolStep(
                tool="rm_git_add",
                params=(
                    "command",
                    "path",
                    "threads",
                    "projects",
                    "message",
                    "run_precommit",
                    "job_id",
                    "summary",
                ),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_git_pre_commit",
                params=(
                    "command",
                    "path",
                    "threads",
                    "projects",
                    "message",
                    "run_precommit",
                    "job_id",
                    "summary",
                ),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_git_commit",
                params=(
                    "command",
                    "path",
                    "threads",
                    "projects",
                    "message",
                    "run_precommit",
                    "job_id",
                    "summary",
                ),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_git_commit_code",
                params=(
                    "command",
                    "path",
                    "threads",
                    "projects",
                    "message",
                    "run_precommit",
                    "job_id",
                    "summary",
                ),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_git_push",
                params=(
                    "command",
                    "path",
                    "threads",
                    "projects",
                    "message",
                    "run_precommit",
                    "job_id",
                    "summary",
                ),
                result=("job_id",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_git_status",
                params=(
                    "command",
                    "path",
                    "threads",
                    "projects",
                    "message",
                    "run_precommit",
                    "job_id",
                    "summary",
                ),
                result=("status", "jobs"),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_git_cancel",
                params=(
                    "command",
                    "path",
                    "threads",
                    "projects",
                    "message",
                    "run_precommit",
                    "job_id",
                    "summary",
                ),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="refuse-raw-git",
        description="Show that a raw git command is retired and refused.",
        steps=(
            ToolStep(
                tool="rm_git_raw",
                params=(
                    "command",
                    "path",
                    "threads",
                    "projects",
                    "message",
                    "run_precommit",
                    "job_id",
                    "summary",
                ),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                    Refusal(
                        "RAW_COMMAND_RETIRED",
                        "raw host commands are retired; use a typed action",
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="inspect-workspace",
        description="Read the workspace project list, branches, map and README.",
        steps=(
            ToolStep(
                tool="rm_workspace_list",
                params=("yml_path",),
                result=("projects",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_workspace_list_branches",
                params=("yml_path",),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_workspace_get_project_map",
                params=(),
                result=("map",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_workspace_discover_projects",
                params=(),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_workspace_get_readme",
                params=("path",),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_workspace_get_consolidated_skill_paths",
                params=(),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="configure-workspace",
        description="Set up the workspace from a manifest, template it, add or create projects and save the configuration.",
        steps=(
            ToolStep(
                tool="rm_workspace_template",
                params=("use_default",),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_workspace_setup",
                params=("yml_path", "install"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_workspace_save",
                params=("yml_path", "config_dict"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_workspace_fleet_evidence_check",
                params=("yml_path", "fleet_evidence_json"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_workspace_load_projects_from_yaml",
                params=("yaml_path",),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_workspace_create_project",
                params=("path",),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_workspace_set_threads",
                params=("threads",),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="install-build-and-test-projects",
        description="Install, build, test and validate workspace projects.",
        steps=(
            ToolStep(
                tool="rm_projects_install",
                params=("threads", "extra"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_projects_build",
                params=("threads", "repositories"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_projects_validate",
                params=("repositories", "failed_only"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_projects_validate_status",
                params=("job_id", "summary"),
                result=("status", "results"),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_projects_test_projects",
                params=("targets", "progress_phase", "progress_dict"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_projects_generate_markdown_summary",
                params=("operation", "results"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_projects_cleanup_artifacts",
                params=("target_dir",),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="bump-versions",
        description="Bump one project's version, bump the fleet, and update a dependency pin.",
        steps=(
            ToolStep(
                tool="rm_projects_bump_version",
                params=("part", "allow_dirty", "path", "dry_run", "verbose", "force"),
                result=("old_version", "new_version"),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_projects_bulk_bump",
                params=("part", "dry_run", "exclude", "verbose"),
                result=("results",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_projects_update_dependency",
                params=("file_path", "package_name", "new_version", "dry_run"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="manage-worktrees",
        description="Open, list, audit, sync and merge isolated worktrees.",
        steps=(
            ToolStep(
                tool="rm_worktree_list",
                params=("repo",),
                result=("worktrees",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_worktree_add",
                params=(
                    "repo",
                    "branch",
                    "base",
                    "into",
                    "adopt",
                    "reflink",
                    "seed_artifacts",
                ),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_worktree_bulk_add",
                params=("repos", "branch", "base"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_worktree_sync",
                params=("repo", "branch", "strategy"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_worktree_merge",
                params=("repo", "branch", "into", "delete_branch"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_worktree_audit",
                params=("repo", "stale_days"),
                result=("worktrees",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="retire-worktrees",
        description="Remove, reset or prune worktrees after their work merged.",
        steps=(
            ToolStep(
                tool="rm_worktree_audit",
                params=("repo", "stale_days"),
                result=("worktrees",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_worktree_remove",
                params=("repo", "branch", "force", "delete_branch"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_worktree_reset_branch",
                params=("repo", "branch", "base", "force"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_worktree_prune",
                params=("repo", "prune_merged"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="run-merge-queue",
        description="Enqueue a branch, run the queue and read its status.",
        steps=(
            ToolStep(
                tool="rm_merge_queue_config",
                params=("repo_path",),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_merge_queue_enqueue",
                params=("repo_path", "branch", "base"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_merge_queue_status",
                params=("repo_path",),
                result=("queue", "state"),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_merge_queue_run",
                params=("repo_path", "batch_size", "push"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_merge_queue_withdraw",
                params=("repo_path", "branch", "reason"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_merge_queue_pause",
                params=("repo_path", "reason"),
                result=("paused", "at"),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_merge_queue_resume",
                params=("repo_path",),
                result=("paused",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="coordinate-builds",
        description="Request a build, read its status, artifacts and explanation, and collect old artifacts.",
        steps=(
            ToolStep(
                tool="rm_build_request",
                params=("repo_path", "spec", "host"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_build_status",
                params=("repo_path", "key", "wait_timeout"),
                result=("state", "key"),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_build_artifacts",
                params=("repo_path", "key"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_build_explain",
                params=("repo_path", "key"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_build_gc",
                params=("keep_recent", "max_age_days"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="run-fleet-gates",
        description="Run the gates over repositories, read status and explain failures; retest what failed.",
        steps=(
            ToolStep(
                tool="rm_gates_repos",
                params=("fleet",),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_gates_run",
                params=("fleet", "repos", "stage", "dry_run", "threads", "timeout"),
                result=("job_id",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_gates_status",
                params=("job_id", "summary"),
                result=("status", "repos"),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_gates_explain",
                params=("job_id", "repo"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_gates_retest",
                params=("job_id", "repo"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="tune-gate-execution",
        description="Profile gate runs, audit fail-fast, plan and apply parallel test runs and set phase direction.",
        steps=(
            ToolStep(
                tool="rm_gates_profile",
                params=("job_id", "top_n"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_gates_audit_fail_fast",
                params=("repos", "escalate"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_gates_xdist_plan",
                params=("repo",),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_gates_xdist_apply",
                params=("repo", "dry_run"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_gates_phase_direction",
                params=("repos",),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_gates_phase_direction_here",
                params=("repo",),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="prepare-docs-readiness",
        description="Preview, apply and verify documentation readiness across a workspace.",
        steps=(
            ToolStep(
                tool="rm_docs_readiness_preview",
                params=("repository", "workspace", "manifest"),
                result=("changes",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                    Refusal(
                        "CONFIRMATION_REQUIRED",
                        "the caller has not confirmed the destructive call",
                    ),
                ),
            ),
            ToolStep(
                tool="rm_docs_readiness_apply",
                params=("repository", "workspace", "manifest", "confirm"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                    Refusal(
                        "CONFIRMATION_REQUIRED",
                        "the caller has not confirmed the destructive call",
                    ),
                ),
            ),
            ToolStep(
                tool="rm_docs_readiness_verify",
                params=("repository", "workspace", "manifest"),
                result=("ready",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                    Refusal(
                        "CONFIRMATION_REQUIRED",
                        "the caller has not confirmed the destructive call",
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="run-lane",
        description="Start a lane worktree, read its environment, diagnose and heal it, and finish it.",
        steps=(
            ToolStep(
                tool="rm_lane_start",
                params=("repo", "branch", "base"),
                result=("path", "branch"),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_lane_env",
                params=("path",),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_lane_doctor",
                params=("path",),
                result=("findings",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_lane_heal",
                params=("path", "force"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_lane_finish",
                params=("path", "force"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="operate-remote-workers",
        description="Register workers, seed them from the inventory, stage and verify source, dispatch a build and receive its artifact.",
        steps=(
            ToolStep(
                tool="rm_remote_workers_seed_from_inventory",
                params=("actor",),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_remote_workers_register_worker",
                params=(
                    "host_id",
                    "cpu_weight",
                    "memory_mib",
                    "disk_mib",
                    "process_slots",
                    "labels",
                    "toolchains",
                ),
                result=("host_id", "state"),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_remote_workers_profile",
                params=("host_id",),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_remote_workers_recheck",
                params=("host_id",),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_remote_workers_stage_source",
                params=("host_id", "repository_id", "origin", "tree_sha"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_remote_workers_verify_source",
                params=("host_id", "repository_id", "expected_sha"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_remote_workers_dispatch_build",
                params=(
                    "host_id",
                    "repository_id",
                    "command",
                    "timeout_seconds",
                    "reservation_id",
                    "work_item_id",
                ),
                result=("attempt", "state"),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_remote_workers_receive_artifact",
                params=("host_id", "relative_path", "declared_digest", "kind"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_remote_workers_host_loss_reconcile",
                params=("host_id", "reason"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="plan-and-roll-out-dependency",
        description="Plan a dependency rollout across the fleet, apply it, release and read its status.",
        steps=(
            ToolStep(
                tool="rm_rollout_plan",
                params=("dependency", "floor", "group", "only", "manifest"),
                result=("repositories",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_rollout_apply",
                params=("dependency", "floor", "only", "jobs", "dry_run"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_rollout_status",
                params=("dependency",),
                result=("state",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
            ToolStep(
                tool="rm_rollout_release",
                params=("dependency", "only", "dry_run"),
                result=("result",),
                refusals=(
                    Refusal(
                        "ACCESS_DENIED", "the credential lacks access to the operation"
                    ),
                    Refusal(
                        "INVALID_ARGUMENT", "the upstream system rejects the input"
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="index-repository-content",
        description="Index a repository's changed files against the previous index state.",
        steps=(
            ToolStep(
                tool="rm_repository_index",
                params=(
                    "repository",
                    "index_state",
                    "semantic_mode",
                    "repo_path",
                ),
                result=(
                    "changed_files",
                    "removed_files",
                    "index_page",
                    "index_state",
                ),
                refusals=(
                    Refusal(
                        "repository_unresolved",
                        "the repository names no registered checkout",
                    ),
                    Refusal(
                        "invalid_type_mode",
                        "the requested index mode is not the index worker's own",
                    ),
                    Refusal(
                        "unsupported_language",
                        "the index worker holds no parser for a changed file's language",
                    ),
                    Refusal(
                        "invalid_index_state",
                        "the carried previous state is not the SDK's own",
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="hydrate-repository-snapshot",
        description="Hydrate one repository revision into the engine through the SDK snapshot transport.",
        steps=(
            ToolStep(
                tool="rm_repository_hydrate",
                params=("repository_id", "ref"),
                result=("revision", "batch_count", "manifest_digest"),
                refusals=(
                    Refusal(
                        "REPOSITORY_UNKNOWN",
                        "no registered checkout answers the repository identity",
                    ),
                    Refusal(
                        "REF_UNRESOLVED",
                        "the ref does not resolve to an immutable revision",
                    ),
                    Refusal(
                        "ENGINE_UNAVAILABLE",
                        "no engine client can be reached; hydration is a failure, never a local-only path",
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="read-code-from-the-graph",
        description="Read files, trees, blame and paths from the engine; the registered clone answers only what the engine does not hold yet.",
        steps=(
            ToolStep(
                tool="rm_code_file",
                params=("repository", "ref", "path"),
                result=("content_base64", "digest"),
                refusals=(
                    Refusal(
                        "not_found",
                        "neither the engine nor a registered clone holds the path",
                    ),
                    Refusal(
                        "transport_unavailable",
                        "the engine is unreachable; the read fails, it never silently falls back",
                    ),
                ),
            ),
            ToolStep(
                tool="rm_code_tree",
                params=("repository", "ref", "path"),
                result=("entries",),
                refusals=(
                    Refusal(
                        "not_found",
                        "neither the engine nor a registered clone holds the repository",
                    ),
                    Refusal(
                        "transport_unavailable",
                        "the engine is unreachable; the read fails, it never silently falls back",
                    ),
                ),
            ),
            ToolStep(
                tool="rm_code_blame",
                params=("repository", "ref", "path"),
                result=("lines",),
                refusals=(
                    Refusal(
                        "not_found",
                        "neither the engine nor a registered clone holds the path",
                    ),
                    Refusal(
                        "transport_unavailable",
                        "the engine is unreachable; the read fails, it never silently falls back",
                    ),
                ),
            ),
            ToolStep(
                tool="rm_code_search",
                params=("repository", "query", "ref"),
                result=("matches",),
                refusals=(
                    Refusal(
                        "not_found",
                        "neither the engine nor a registered clone holds the repository",
                    ),
                    Refusal(
                        "transport_unavailable",
                        "the engine is unreachable; the search fails, it never silently falls back",
                    ),
                ),
            ),
        ),
    ),
    ToolUseContract(
        task="materialize-approved-proposal",
        description="Materialize one approved change proposal into a queued git candidate.",
        steps=(
            ToolStep(
                tool="rm_proposal_materialize",
                params=("proposal", "approval", "idempotency_key", "path"),
                result=("state", "commit_sha", "queue_accepted"),
                refusals=(
                    Refusal(
                        "INVALID_ARGUMENT",
                        "the proposal or approval document does not validate",
                    ),
                    Refusal(
                        "REFUSED",
                        "the service refused the request: unauthorized, expired, stale base, rejected path, failed gate or queue conflict",
                    ),
                ),
            ),
        ),
    ),
)

LINKS = (
    SurfaceLink(
        task="develop-source-through-changesets",
        tools=(
            "rm_source_tree",
            "rm_source_blob",
            "rm_source_diff",
            "rm_source_history",
            "rm_source_blame",
            "rm_source_commit",
            "rm_source_land",
            "rm_source_revert",
            "rm_source_import",
            "rm_source_wave_step",
        ),
        prompts=(
            "repository-manager-operator",
            "repository-manager-repository-maintainer",
        ),
        skills=(
            "repository-manager-development",
            "repository-manager-source-changesets",
        ),
    ),
    SurfaceLink(
        task="enumerate-and-ingest-repositories",
        tools=(
            "rm_git_enumerate",
            "rm_workspace_list",
        ),
        prompts=(
            "repository-manager-operator",
            "repository-manager-repository-maintainer",
        ),
        skills=(
            "repository-manager-bulk-git-operations",
            "repository-manager-fleet-scale-operations",
        ),
    ),
    SurfaceLink(
        task="clone-repositories",
        tools=(
            "rm_git_clone_repository",
            "rm_git_clone",
            "rm_git_status",
        ),
        prompts=(
            "repository-manager-operator",
            "repository-manager-repository-maintainer",
        ),
        skills=("repository-manager-bulk-git-operations",),
    ),
    SurfaceLink(
        task="sync-repositories",
        tools=(
            "rm_git_pull",
            "rm_git_status",
        ),
        prompts=(
            "repository-manager-operator",
            "repository-manager-repository-maintainer",
        ),
        skills=("repository-manager-bulk-git-operations",),
    ),
    SurfaceLink(
        task="bulk-commit-and-push",
        tools=(
            "rm_git_add",
            "rm_git_pre_commit",
            "rm_git_commit",
            "rm_git_commit_code",
            "rm_git_push",
            "rm_git_status",
            "rm_git_cancel",
        ),
        prompts=(
            "repository-manager-operator",
            "repository-manager-repository-maintainer",
        ),
        skills=(
            "repository-manager-bulk-git-operations",
            "repository-manager-fleet-scale-operations",
        ),
    ),
    SurfaceLink(
        task="refuse-raw-git",
        tools=("rm_git_raw",),
        prompts=(
            "repository-manager-operator",
            "repository-manager-repository-maintainer",
        ),
        skills=("repository-manager-bulk-git-operations",),
    ),
    SurfaceLink(
        task="inspect-workspace",
        tools=(
            "rm_workspace_list",
            "rm_workspace_list_branches",
            "rm_workspace_get_project_map",
            "rm_workspace_discover_projects",
            "rm_workspace_get_readme",
            "rm_workspace_get_consolidated_skill_paths",
        ),
        prompts=(
            "repository-manager-operator",
            "repository-manager-repository-maintainer",
            "repository-manager-release-engineer",
        ),
        skills=("repository-manager-operations",),
    ),
    SurfaceLink(
        task="configure-workspace",
        tools=(
            "rm_workspace_template",
            "rm_workspace_setup",
            "rm_workspace_save",
            "rm_workspace_fleet_evidence_check",
            "rm_workspace_load_projects_from_yaml",
            "rm_workspace_create_project",
            "rm_workspace_set_threads",
        ),
        prompts=(
            "repository-manager-operator",
            "repository-manager-repository-maintainer",
        ),
        skills=(
            "repository-manager-operations",
            "repository-manager-worker-operations",
        ),
    ),
    SurfaceLink(
        task="install-build-and-test-projects",
        tools=(
            "rm_projects_install",
            "rm_projects_build",
            "rm_projects_validate",
            "rm_projects_validate_status",
            "rm_projects_test_projects",
            "rm_projects_generate_markdown_summary",
            "rm_projects_cleanup_artifacts",
        ),
        prompts=("repository-manager-operator", "repository-manager-release-engineer"),
        skills=(
            "repository-manager-workspace-validation",
            "repository-manager-workspace-release",
        ),
    ),
    SurfaceLink(
        task="bump-versions",
        tools=(
            "rm_projects_bump_version",
            "rm_projects_bulk_bump",
            "rm_projects_update_dependency",
        ),
        prompts=("repository-manager-operator", "repository-manager-release-engineer"),
        skills=("repository-manager-workspace-release",),
    ),
    SurfaceLink(
        task="manage-worktrees",
        tools=(
            "rm_worktree_list",
            "rm_worktree_add",
            "rm_worktree_bulk_add",
            "rm_worktree_sync",
            "rm_worktree_merge",
            "rm_worktree_audit",
        ),
        prompts=(
            "repository-manager-operator",
            "repository-manager-repository-maintainer",
        ),
        skills=(
            "repository-manager-worktree-orchestration",
            "repository-manager-parallel-lane-orchestration",
        ),
    ),
    SurfaceLink(
        task="retire-worktrees",
        tools=(
            "rm_worktree_audit",
            "rm_worktree_remove",
            "rm_worktree_reset_branch",
            "rm_worktree_prune",
        ),
        prompts=(
            "repository-manager-operator",
            "repository-manager-repository-maintainer",
        ),
        skills=("repository-manager-worktree-orchestration",),
    ),
    SurfaceLink(
        task="run-merge-queue",
        tools=(
            "rm_merge_queue_config",
            "rm_merge_queue_enqueue",
            "rm_merge_queue_status",
            "rm_merge_queue_run",
            "rm_merge_queue_withdraw",
            "rm_merge_queue_pause",
            "rm_merge_queue_resume",
        ),
        prompts=(
            "repository-manager-operator",
            "repository-manager-repository-maintainer",
        ),
        skills=(
            "repository-manager-merge-and-reconcile",
            "repository-manager-parallel-lane-orchestration",
        ),
    ),
    SurfaceLink(
        task="coordinate-builds",
        tools=(
            "rm_build_request",
            "rm_build_status",
            "rm_build_artifacts",
            "rm_build_explain",
            "rm_build_gc",
        ),
        prompts=("repository-manager-operator", "repository-manager-release-engineer"),
        skills=("repository-manager-build-coordination",),
    ),
    SurfaceLink(
        task="run-fleet-gates",
        tools=(
            "rm_gates_repos",
            "rm_gates_run",
            "rm_gates_status",
            "rm_gates_explain",
            "rm_gates_retest",
        ),
        prompts=("repository-manager-operator", "repository-manager-release-engineer"),
        skills=(
            "repository-manager-gate-execution",
            "repository-manager-candidate-certification",
        ),
    ),
    SurfaceLink(
        task="tune-gate-execution",
        tools=(
            "rm_gates_profile",
            "rm_gates_audit_fail_fast",
            "rm_gates_xdist_plan",
            "rm_gates_xdist_apply",
            "rm_gates_phase_direction",
            "rm_gates_phase_direction_here",
        ),
        prompts=("repository-manager-operator", "repository-manager-release-engineer"),
        skills=("repository-manager-gate-execution",),
    ),
    SurfaceLink(
        task="prepare-docs-readiness",
        tools=(
            "rm_docs_readiness_preview",
            "rm_docs_readiness_apply",
            "rm_docs_readiness_verify",
        ),
        prompts=("repository-manager-operator", "repository-manager-release-engineer"),
        skills=(
            "repository-manager-workspace-release",
            "repository-manager-fleet-scale-operations",
        ),
    ),
    SurfaceLink(
        task="run-lane",
        tools=(
            "rm_lane_start",
            "rm_lane_env",
            "rm_lane_doctor",
            "rm_lane_heal",
            "rm_lane_finish",
        ),
        prompts=(
            "repository-manager-operator",
            "repository-manager-repository-maintainer",
        ),
        skills=(
            "repository-manager-lane-lifecycle",
            "repository-manager-parallel-lane-orchestration",
            "repository-manager-development-lifecycle",
        ),
    ),
    SurfaceLink(
        task="operate-remote-workers",
        tools=(
            "rm_remote_workers_seed_from_inventory",
            "rm_remote_workers_register_worker",
            "rm_remote_workers_profile",
            "rm_remote_workers_recheck",
            "rm_remote_workers_stage_source",
            "rm_remote_workers_verify_source",
            "rm_remote_workers_dispatch_build",
            "rm_remote_workers_receive_artifact",
            "rm_remote_workers_host_loss_reconcile",
        ),
        prompts=("repository-manager-operator", "repository-manager-release-engineer"),
        skills=("repository-manager-worker-operations",),
    ),
    SurfaceLink(
        task="plan-and-roll-out-dependency",
        tools=(
            "rm_rollout_plan",
            "rm_rollout_apply",
            "rm_rollout_status",
            "rm_rollout_release",
        ),
        prompts=("repository-manager-operator", "repository-manager-release-engineer"),
        skills=(
            "repository-manager-workspace-release",
            "repository-manager-fleet-scale-operations",
        ),
    ),
    SurfaceLink(
        task="index-repository-content",
        tools=("rm_repository_index",),
        prompts=(
            "repository-manager-operator",
            "repository-manager-repository-maintainer",
        ),
        skills=("repository-manager-source-changesets",),
    ),
    SurfaceLink(
        task="hydrate-repository-snapshot",
        tools=("rm_repository_hydrate",),
        prompts=(
            "repository-manager-operator",
            "repository-manager-repository-maintainer",
        ),
        skills=(
            "repository-manager-source-changesets",
            "repository-manager-bulk-git-operations",
        ),
    ),
    SurfaceLink(
        task="read-code-from-the-graph",
        tools=(
            "rm_code_file",
            "rm_code_tree",
            "rm_code_blame",
            "rm_code_search",
        ),
        prompts=(
            "repository-manager-operator",
            "repository-manager-repository-maintainer",
        ),
        skills=("repository-manager-source-changesets",),
    ),
    SurfaceLink(
        task="materialize-approved-proposal",
        tools=("rm_proposal_materialize",),
        prompts=(
            "repository-manager-operator",
            "repository-manager-repository-maintainer",
        ),
        skills=("repository-manager-merge-and-reconcile",),
    ),
)

LOCATIONS = (
    DataLocation(
        name="workspace-projects",
        holds=("GitRepository", "Project"),
        instance="REPOSITORY_MANAGER_WORKSPACE",
        read_tool="rm_workspace_list",
        federation_key="fullPath",
    ),
    DataLocation(
        name="worktrees",
        holds=("Worktree",),
        instance="REPOSITORY_MANAGER_WORKSPACE",
        read_tool="rm_worktree_list",
        federation_key="path",
    ),
)

ROLES = (
    BusinessRole(
        name="repository maintainer",
        description="Keep the workspace projects cloned, current, committed and pushed on isolated worktrees.",
        tasks=(
            "enumerate-and-ingest-repositories",
            "clone-repositories",
            "sync-repositories",
            "bulk-commit-and-push",
            "refuse-raw-git",
            "inspect-workspace",
            "configure-workspace",
            "manage-worktrees",
            "retire-worktrees",
            "run-merge-queue",
            "run-lane",
        ),
    ),
    BusinessRole(
        name="release engineer",
        description="Validate, build, gate, version and roll out the fleet.",
        tasks=(
            "install-build-and-test-projects",
            "bump-versions",
            "coordinate-builds",
            "run-fleet-gates",
            "tune-gate-execution",
            "prepare-docs-readiness",
            "plan-and-roll-out-dependency",
            "operate-remote-workers",
            "inspect-workspace",
        ),
    ),
)


# Effects of the hand-written and reflected tools the SDK cannot classify by name.
EFFECTS = {
    "rm_build_artifacts": "read",
    "rm_build_explain": "read",
    "rm_build_gc": "destructive",
    "rm_build_request": "write",
    "rm_code_blame": "read",
    "rm_code_file": "read",
    "rm_code_search": "read",
    "rm_code_tree": "read",
    "rm_docs_readiness_apply": "write",
    "rm_gates_audit_fail_fast": "read",
    "rm_gates_explain": "read",
    "rm_gates_phase_direction": "read",
    "rm_gates_phase_direction_here": "read",
    "rm_gates_profile": "read",
    "rm_gates_repos": "read",
    "rm_gates_retest": "write",
    "rm_gates_run": "write",
    "rm_gates_xdist_apply": "write",
    "rm_gates_xdist_plan": "read",
    "rm_git_add": "write",
    "rm_git_clone": "write",
    "rm_git_clone_repository": "write",
    "rm_git_commit": "write",
    "rm_git_commit_code": "write",
    "rm_git_enumerate": "read",
    "rm_git_pre_commit": "write",
    "rm_git_pull": "write",
    "rm_git_push": "destructive",
    "rm_git_raw": "destructive",
    "rm_lane_doctor": "read",
    "rm_lane_env": "read",
    "rm_lane_finish": "write",
    "rm_lane_heal": "destructive",
    "rm_lane_start": "write",
    "rm_merge_queue_config": "read",
    "rm_merge_queue_enqueue": "write",
    "rm_merge_queue_pause": "write",
    "rm_merge_queue_resume": "write",
    "rm_merge_queue_run": "destructive",
    "rm_merge_queue_withdraw": "write",
    "rm_projects_build": "write",
    "rm_projects_bulk_bump": "write",
    "rm_projects_bump_version": "write",
    "rm_projects_cleanup_artifacts": "write",
    "rm_projects_generate_markdown_summary": "read",
    "rm_projects_install": "write",
    "rm_projects_test_projects": "write",
    "rm_projects_update_dependency": "write",
    "rm_projects_validate": "write",
    "rm_projects_validate_status": "read",
    "rm_proposal_materialize": "write",
    "rm_remote_workers_dispatch_build": "destructive",
    "rm_remote_workers_host_loss_reconcile": "destructive",
    "rm_remote_workers_profile": "read",
    "rm_remote_workers_receive_artifact": "write",
    "rm_remote_workers_recheck": "read",
    "rm_remote_workers_register_worker": "write",
    "rm_remote_workers_seed_from_inventory": "write",
    "rm_remote_workers_stage_source": "write",
    "rm_repository_hydrate": "write",
    "rm_repository_index": "read",
    "rm_rollout_apply": "destructive",
    "rm_rollout_plan": "write",
    "rm_rollout_release": "destructive",
    "rm_source_import": "write",
    "rm_workspace_create_project": "write",
    "rm_workspace_discover_projects": "read",
    "rm_workspace_fleet_evidence_check": "read",
    "rm_workspace_load_projects_from_yaml": "read",
    "rm_workspace_save": "write",
    "rm_workspace_set_threads": "write",
    "rm_workspace_setup": "write",
    "rm_workspace_template": "write",
    "rm_worktree_add": "write",
    "rm_worktree_audit": "destructive",
    "rm_worktree_bulk_add": "write",
    "rm_worktree_merge": "destructive",
    "rm_worktree_sync": "write",
}
