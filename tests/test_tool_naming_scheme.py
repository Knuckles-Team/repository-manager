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
