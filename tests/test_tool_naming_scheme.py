"""CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R011: every tool is served once, in the rm_<group>_<action> scheme."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from repository_manager.mcp_server import get_mcp_instance

pytestmark = pytest.mark.spec("CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R011")

# Direct tools that repeated a routed rm_ action, with the routed tool that serves the job.
TWINS = {
    "repository_manager_add_project": "rm_git_add",
    "repository_manager_add_projects": "rm_git_add",
    "repository_manager_clone_projects": "rm_git_clone",
    "repository_manager_commit_project": "rm_git_commit",
    "repository_manager_commit_projects": "rm_git_commit",
    "repository_manager_commit_code_project": "rm_git_commit_code",
    "repository_manager_commit_code_projects": "rm_git_commit_code",
    "repository_manager_pre_commit": "rm_git_pre_commit",
    "repository_manager_pre_commit_projects": "rm_git_pre_commit",
    "repository_manager_pull_project": "rm_git_pull",
    "repository_manager_pull_projects": "rm_git_pull",
    "repository_manager_push_project": "rm_git_push",
    "repository_manager_push_projects": "rm_git_push",
    "repository_manager_git_action": "rm_git_raw",
    "repository_ingest_repositories": "rm_git_enumerate",
    "repository_manager_install_project": "rm_projects_install",
    "repository_manager_install_projects": "rm_projects_install",
    "repository_manager_build_projects": "rm_projects_build",
    "repository_manager_validate_and_release": "rm_projects_validate",
    "repository_manager_validate_single_project": "rm_projects_validate",
    "repository_manager_get_workspace_projects": "rm_workspace_list",
    "repository_manager_list_branches": "rm_workspace_list_branches",
    "repository_manager_generate_workspace_template": "rm_workspace_template",
    "repository_manager_setup_from_yaml": "rm_workspace_setup",
    "repository_manager_save_workspace_config": "rm_workspace_save",
    "repository_manager_worktree_hygiene": "rm_worktree_audit",
}
# Direct tools with no routed twin, renamed into the scheme.
RENAMED = {
    "repository_manager_clone_repository": "rm_git_clone_repository",
    "repository_manager_bump_version": "rm_projects_bump_version",
    "repository_manager_bulk_bump": "rm_projects_bulk_bump",
    "repository_manager_test_projects": "rm_projects_test_projects",
    "repository_manager_update_dependency": "rm_projects_update_dependency",
    "repository_manager_cleanup_artifacts": "rm_projects_cleanup_artifacts",
    "repository_manager_generate_markdown_summary": "rm_projects_generate_markdown_summary",
    "repository_manager_create_project": "rm_workspace_create_project",
    "repository_manager_set_threads": "rm_workspace_set_threads",
    "repository_manager_get_readme": "rm_workspace_get_readme",
    "repository_manager_get_consolidated_skill_paths": "rm_workspace_get_consolidated_skill_paths",
    "repository_manager_get_project_map": "rm_workspace_get_project_map",
    "repository_manager_load_projects_from_yaml": "rm_workspace_load_projects_from_yaml",
    "repository_manager_discover_projects": "rm_workspace_discover_projects",
    "repository_file": "rm_code_file",
    "repository_tree": "rm_code_tree",
    "repository_blame": "rm_code_blame",
    "repository_search": "rm_code_search",
    "index_repository": "rm_repository_index",
    "rm_materialize": "rm_proposal_materialize",
}
FIRST_GENERATION = (*TWINS, *RENAMED)
PACKAGE = Path(__file__).resolve().parents[1] / "repository_manager"


def _served() -> set[str]:
    _mcp, _args, _middlewares, _tags = get_mcp_instance()
    return {tool.name for tool in asyncio.run(_mcp.list_tools())}


def test_every_served_tool_is_in_the_rm_scheme() -> None:
    served = _served()
    assert sorted(name for name in served if not name.startswith("rm_")) == []
    assert not served & set(FIRST_GENERATION)
    assert set(TWINS.values()) | set(RENAMED.values()) <= served


def test_no_prompt_or_contract_names_a_first_generation_tool() -> None:
    text = (PACKAGE / "connector_contracts.py").read_text(encoding="utf-8")
    for prompt in sorted((PACKAGE / "prompts").glob("*.json")):
        text += json.dumps(json.loads(prompt.read_text(encoding="utf-8")))
    assert [name for name in FIRST_GENERATION if f'"{name}"' in text] == []


def test_rm_git_enumerate_keeps_the_max_repos_cap():
    """The cap of the retired ingest tool is served on rm_git_enumerate and reaches the enumerators."""
    from unittest.mock import AsyncMock, MagicMock, patch

    mcp, _, _, _ = get_mcp_instance()
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    tool = tools["rm_git_enumerate"]
    field = tool.parameters["properties"]["max_repos"]
    assert (
        "required" not in tool.parameters
        or "max_repos" not in tool.parameters["required"]
    )
    assert field.get("default") is None

    seen: dict[str, dict] = {}

    def fake(kind):
        def _enum(**kw):
            seen[kind] = kw
            return []

        return _enum

    for vcs, kind in (("gitlab", "gitlab"), ("github", "github")):
        with (
            patch("repository_manager.vcs_enumerator.enumerate_gitlab", fake("gitlab")),
            patch("repository_manager.vcs_enumerator.enumerate_github", fake("github")),
            patch("repository_manager.vcs_enumerator.write_manifest", return_value="m"),
            patch(
                "repository_manager.kg_ingest.ingest_repositories",
                new=AsyncMock(return_value=0),
            ),
            patch(
                "repository_manager.mcp_server.get_git_instance",
                return_value=MagicMock(),
            ),
        ):
            res = asyncio.run(
                tool.fn(
                    command=vcs,
                    path=None,
                    threads=None,
                    projects=None,
                    max_repos=3,
                    ctx=None,
                )
            )
        assert res["status"] == "ok"
        assert seen[kind]["max_repos"] == 3


#: Every tool the previous PyPI release served.
PREVIOUS_RELEASE_TOOLS = (
    "repository_ingest_repositories",
    "repository_manager_add_project",
    "repository_manager_add_projects",
    "repository_manager_build_projects",
    "repository_manager_bulk_bump",
    "repository_manager_bump_version",
    "repository_manager_cleanup_artifacts",
    "repository_manager_clone_projects",
    "repository_manager_clone_repository",
    "repository_manager_commit_code_project",
    "repository_manager_commit_code_projects",
    "repository_manager_commit_project",
    "repository_manager_commit_projects",
    "repository_manager_create_project",
    "repository_manager_discover_projects",
    "repository_manager_generate_markdown_summary",
    "repository_manager_generate_workspace_template",
    "repository_manager_get_consolidated_skill_paths",
    "repository_manager_get_project_map",
    "repository_manager_get_readme",
    "repository_manager_get_workspace_projects",
    "repository_manager_git_action",
    "repository_manager_install_project",
    "repository_manager_install_projects",
    "repository_manager_list_branches",
    "repository_manager_load_projects_from_yaml",
    "repository_manager_pre_commit",
    "repository_manager_pre_commit_projects",
    "repository_manager_pull_project",
    "repository_manager_pull_projects",
    "repository_manager_push_project",
    "repository_manager_push_projects",
    "repository_manager_save_workspace_config",
    "repository_manager_set_threads",
    "repository_manager_setup_from_yaml",
    "repository_manager_test_projects",
    "repository_manager_update_dependency",
    "repository_manager_validate_and_release",
    "repository_manager_validate_single_project",
    "repository_manager_worktree_hygiene",
    "rm_build_artifacts",
    "rm_build_explain",
    "rm_build_gc",
    "rm_build_request",
    "rm_build_status",
    "rm_concepts_get",
    "rm_concepts_list",
    "rm_concepts_materialize",
    "rm_concepts_reconcile",
    "rm_concepts_release",
    "rm_concepts_reserve",
    "rm_concepts_verify_candidate",
    "rm_concepts_verify_generation",
    "rm_docs_readiness_apply",
    "rm_docs_readiness_preview",
    "rm_docs_readiness_verify",
    "rm_gates_audit_fail_fast",
    "rm_gates_explain",
    "rm_gates_phase_direction",
    "rm_gates_phase_direction_here",
    "rm_gates_profile",
    "rm_gates_repos",
    "rm_gates_retest",
    "rm_gates_run",
    "rm_gates_status",
    "rm_gates_xdist_apply",
    "rm_gates_xdist_plan",
    "rm_git_add",
    "rm_git_cancel",
    "rm_git_clone",
    "rm_git_commit",
    "rm_git_commit_code",
    "rm_git_enumerate",
    "rm_git_pre_commit",
    "rm_git_pull",
    "rm_git_push",
    "rm_git_raw",
    "rm_git_status",
    "rm_lane_doctor",
    "rm_lane_env",
    "rm_lane_finish",
    "rm_lane_heal",
    "rm_lane_start",
    "rm_merge_queue_config",
    "rm_merge_queue_enqueue",
    "rm_merge_queue_run",
    "rm_merge_queue_status",
    "rm_merge_queue_withdraw",
    "rm_projects_build",
    "rm_projects_install",
    "rm_projects_validate",
    "rm_projects_validate_status",
    "rm_remote_workers_dispatch_build",
    "rm_remote_workers_host_loss_reconcile",
    "rm_remote_workers_profile",
    "rm_remote_workers_receive_artifact",
    "rm_remote_workers_recheck",
    "rm_remote_workers_register_worker",
    "rm_remote_workers_seed_from_inventory",
    "rm_remote_workers_stage_source",
    "rm_remote_workers_verify_source",
    "rm_rollout_apply",
    "rm_rollout_plan",
    "rm_rollout_release",
    "rm_rollout_status",
    "rm_workspace_fleet_evidence_check",
    "rm_workspace_list",
    "rm_workspace_list_branches",
    "rm_workspace_save",
    "rm_workspace_setup",
    "rm_workspace_template",
    "rm_worktree_add",
    "rm_worktree_audit",
    "rm_worktree_bulk_add",
    "rm_worktree_list",
    "rm_worktree_merge",
    "rm_worktree_prune",
    "rm_worktree_remove",
    "rm_worktree_reset_branch",
    "rm_worktree_sync",
)
#: The previous-release tools this release no longer serves, and the served tool that replaces each
#: (None: removed with no successor).
RETIRED_TOOLS = {
    "repository_ingest_repositories": "rm_git_enumerate",
    "repository_manager_add_project": "rm_git_add",
    "repository_manager_add_projects": "rm_git_add",
    "repository_manager_build_projects": "rm_projects_build",
    "repository_manager_bulk_bump": "rm_projects_bulk_bump",
    "repository_manager_bump_version": "rm_projects_bump_version",
    "repository_manager_cleanup_artifacts": "rm_projects_cleanup_artifacts",
    "repository_manager_clone_projects": "rm_git_clone",
    "repository_manager_clone_repository": "rm_git_clone_repository",
    "repository_manager_commit_code_project": "rm_git_commit_code",
    "repository_manager_commit_code_projects": "rm_git_commit_code",
    "repository_manager_commit_project": "rm_git_commit",
    "repository_manager_commit_projects": "rm_git_commit",
    "repository_manager_create_project": "rm_workspace_create_project",
    "repository_manager_discover_projects": "rm_workspace_discover_projects",
    "repository_manager_generate_markdown_summary": "rm_projects_generate_markdown_summary",
    "repository_manager_generate_workspace_template": "rm_workspace_template",
    "repository_manager_get_consolidated_skill_paths": "rm_workspace_get_consolidated_skill_paths",
    "repository_manager_get_project_map": "rm_workspace_get_project_map",
    "repository_manager_get_readme": "rm_workspace_get_readme",
    "repository_manager_get_workspace_projects": "rm_workspace_list",
    "repository_manager_git_action": "rm_git_raw",
    "repository_manager_install_project": "rm_projects_install",
    "repository_manager_install_projects": "rm_projects_install",
    "repository_manager_list_branches": "rm_workspace_list_branches",
    "repository_manager_load_projects_from_yaml": "rm_workspace_load_projects_from_yaml",
    "repository_manager_pre_commit": "rm_git_pre_commit",
    "repository_manager_pre_commit_projects": "rm_git_pre_commit",
    "repository_manager_pull_project": "rm_git_pull",
    "repository_manager_pull_projects": "rm_git_pull",
    "repository_manager_push_project": "rm_git_push",
    "repository_manager_push_projects": "rm_git_push",
    "repository_manager_save_workspace_config": "rm_workspace_save",
    "repository_manager_set_threads": "rm_workspace_set_threads",
    "repository_manager_setup_from_yaml": "rm_workspace_setup",
    "repository_manager_test_projects": "rm_projects_test_projects",
    "repository_manager_update_dependency": "rm_projects_update_dependency",
    "repository_manager_validate_and_release": "rm_projects_validate",
    "repository_manager_validate_single_project": "rm_projects_validate",
    "repository_manager_worktree_hygiene": "rm_worktree_audit",
    "rm_concepts_get": None,
    "rm_concepts_list": None,
    "rm_concepts_materialize": None,
    "rm_concepts_reconcile": None,
    "rm_concepts_release": None,
    "rm_concepts_reserve": None,
    "rm_concepts_verify_candidate": None,
    "rm_concepts_verify_generation": None,
}


def test_retired_tool_names_point_to_their_successors() -> None:
    """Each lost name is declared retired, no longer served, and its successor is served."""
    from scion_sdk.connector_builder.check_tool_parity import declared_retired_tools, lost_tools

    served = _served()
    retired = declared_retired_tools(Path(__file__).resolve().parents[1])
    assert set(RETIRED_TOOLS) <= retired
    assert not set(RETIRED_TOOLS) & served
    assert {new for new in RETIRED_TOOLS.values() if new} <= served
    # The previous release served every old name; with the declaration none is a lost tool,
    # and the declared names are exactly the lost ones.
    assert lost_tools(set(PREVIOUS_RELEASE_TOOLS), served, retired) == []
    assert lost_tools(set(PREVIOUS_RELEASE_TOOLS), served, set()) == sorted(RETIRED_TOOLS)
