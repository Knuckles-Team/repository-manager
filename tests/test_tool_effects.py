"""Every served tool states what it does, and a change waits for confirmation."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client, FastMCP
from mcp.shared.exceptions import MCPError
from mcp.types import ToolAnnotations
from scion_sdk.mcp.call_context import APPROVAL_META_KEY
from scion_sdk.mcp.destructive import declared_destructive_actions

from repository_manager import mcp_server, worktree
from repository_manager.api import git_operations
from repository_manager.connector_contracts import EFFECTS
from repository_manager.tool_effects import action_effects

PROJECT_URL = "https://example.org/demo.git"

#: The tools that only read. Each was compared with the code it calls; every
#: other served tool changes a file, a ref, a remote, a queue or a record.
READS = frozenset(
    {
        "index_repository",
        "repository_blame",
        "repository_file",
        "repository_manager_discover_projects",
        "repository_manager_generate_markdown_summary",
        "repository_manager_get_consolidated_skill_paths",
        "repository_manager_get_project_map",
        "repository_manager_get_readme",
        "repository_manager_get_workspace_projects",
        "repository_manager_list_branches",
        "repository_search",
        "repository_tree",
        "rm_build_artifacts",
        "rm_build_explain",
        "rm_build_status",
        "rm_docs_readiness_preview",
        "rm_docs_readiness_verify",
        "rm_gates_audit_fail_fast",
        "rm_gates_explain",
        "rm_gates_phase_direction",
        "rm_gates_phase_direction_here",
        "rm_gates_profile",
        "rm_gates_status",
        "rm_gates_xdist_plan",
        "rm_git_status",
        "rm_lane_doctor",
        "rm_lane_env",
        "rm_merge_queue_config",
        "rm_merge_queue_status",
        "rm_projects_validate_status",
        "rm_remote_workers_profile",
        "rm_remote_workers_recheck",
        "rm_remote_workers_verify_source",
        "rm_rollout_drift",
        "rm_rollout_preview",
        "rm_rollout_status",
        "rm_source_blame",
        "rm_source_blob",
        "rm_source_diff",
        "rm_source_history",
        "rm_source_tree",
        "rm_workspace_fleet_evidence_check",
        "rm_workspace_list",
        "rm_workspace_list_branches",
        "rm_worktree_audit",
        "rm_worktree_list",
    }
)

#: The ordinary writes: they lease a worktree, open a branch, stage or commit
#: locally. Nothing is sent and no work is lost, so they ask for no approval.
WRITES = frozenset(
    {
        "repository_manager_add_project",
        "repository_manager_add_projects",
        "repository_manager_commit_code_project",
        "repository_manager_commit_code_projects",
        "repository_manager_commit_project",
        "repository_manager_commit_projects",
        "rm_git_add",
        "rm_git_commit",
        "rm_git_commit_code",
        "rm_lane_start",
        "rm_worktree_add",
        "rm_worktree_bulk_add",
    }
)


def _git(*args: str, cwd: Path) -> str:
    done = subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A workspace whose manifest declares one real checkout, with its own state."""
    for name in ("STATE", "CONFIG", "CACHE", "DATA"):
        monkeypatch.setenv(f"XDG_{name}_HOME", str(tmp_path / name.lower()))
    root = tmp_path / "ws"
    checkout = root / "demo"
    checkout.mkdir(parents=True)
    _git("init", "-q", "-b", "main", cwd=checkout)
    _git("config", "user.email", "dev@example.org", cwd=checkout)
    _git("config", "user.name", "dev", cwd=checkout)
    _git("remote", "add", "origin", PROJECT_URL, cwd=checkout)
    (checkout / "README.md").write_text("# demo\n")
    (checkout / ".pre-commit-config.yaml").write_text("repos: []\n")
    _git("add", "README.md", ".pre-commit-config.yaml", cwd=checkout)
    _git("commit", "-qm", "base", cwd=checkout)
    (root / "workspace.yml").write_text(
        f"name: demo\npath: {root}\ndescription: demo\n"
        f"repositories:\n  - url: {PROJECT_URL}\n    description: demo\n"
        "subdirectories: {}\n"
    )
    monkeypatch.setattr(mcp_server, "DEFAULT_WORKSPACE", str(root))
    # Read at import, so the state folder above does not move it.
    monkeypatch.setattr(worktree, "WORKTREE_ROOT", str(tmp_path / "worktrees"))
    yield root


def _server() -> FastMCP:
    argv, sys.argv = sys.argv, ["repository-manager"]
    try:
        return [x for x in mcp_server.get_mcp_instance() if isinstance(x, FastMCP)][0]
    finally:
        sys.argv = argv


_APPROVED = {APPROVAL_META_KEY: "test"}


def _call(tool: str, /, *, meta: Any = _APPROVED, **arguments: Any) -> Any:
    async def run() -> Any:
        async with Client(_server()) as client:
            result = await client.call_tool(
                tool,
                arguments,
                meta=meta,
            )
            if result.structured_content is not None:
                return result.structured_content
            return json.loads(result.content[0].text)

    return asyncio.run(run())


def _sample(schema: dict[str, Any]) -> Any:
    """A value the parameter schema accepts."""
    for option in schema.get("anyOf", ()):
        return _sample(option)
    if schema.get("enum"):
        return schema["enum"][0]
    return {
        "integer": max(1, int(schema.get("minimum", 1))),
        "number": 1,
        "boolean": False,
        "array": [],
        "object": {},
    }.get(schema.get("type", "string"), "x")


def _promise(tool: Any) -> tuple[bool | None, bool | None, Any]:
    """What a tool says about itself: read-only, destructive, the default of ``confirm``."""
    effect = tool.annotations or ToolAnnotations()
    confirm = tool.parameters["properties"].get("confirm", {"default": "not offered"})
    return effect.read_only_hint, effect.destructive_hint, confirm["default"]


# spec: CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020
@pytest.mark.spec("CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020")
def test_every_served_tool_is_a_read_a_write_or_a_confirmed_change() -> None:
    served = {t.name: _promise(t) for t in asyncio.run(_server().list_tools())}
    a_read = (True, False, "not offered")
    a_write = (False, False, "not offered")
    a_confirmed_change = (False, True, False)
    declared: dict[str, tuple[bool | None, bool | None, Any]] = {
        **dict.fromkeys(served, a_confirmed_change),
        **dict.fromkeys(READS, a_read),
        **dict.fromkeys(WRITES, a_write),
    }
    assert served == declared
    assert {n for n, effect in EFFECTS.items() if effect == "write"} == WRITES


# spec: CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020
@pytest.mark.spec("CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020")
def test_every_change_refuses_without_confirmation(workspace: Path) -> None:
    checkout = workspace / "demo"
    before = (
        _git("for-each-ref", cwd=checkout),
        _git("status", "--short", cwd=checkout),
        sorted(p.name for p in workspace.iterdir()),
    )

    async def run() -> dict[str, str]:
        answers: dict[str, str] = {}
        async with Client(_server()) as client:
            for tool in await client.list_tools():
                if tool.name in READS | WRITES:
                    continue
                schema = tool.input_schema
                arguments = {
                    name: _sample(schema["properties"][name])
                    for name in schema.get("required", ())
                }
                with pytest.raises(MCPError) as refused:
                    await client.call_tool(tool.name, arguments)
                answers[tool.name] = str(refused.value)
        return answers

    answers = asyncio.run(run())
    assert len(answers) > 70
    assert {"rm_git_push", "rm_worktree_merge", "rm_worktree_remove"} <= set(answers)
    assert {n: a for n, a in answers.items() if "approval_required" not in a} == {}
    assert before == (
        _git("for-each-ref", cwd=checkout),
        _git("status", "--short", cwd=checkout),
        sorted(p.name for p in workspace.iterdir()),
    )


# spec: CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020
@pytest.mark.spec("CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020")
def test_an_action_nobody_classified_is_a_change() -> None:
    @action_effects(("look", "alter"), reads=("look",))
    async def tool(action: str, confirm: bool = False, ctx: Any = None) -> dict:
        return {"ran": action}

    assert declared_destructive_actions(tool) == {"alter"}
    with pytest.raises(ValueError, match="unknown actions"):
        action_effects(("look",), reads=("lok",))
    with pytest.raises(ValueError, match="one effect"):
        action_effects(("look",), reads=("look",), writes=("look",))
    with pytest.raises(ValueError, match="confirm"):

        @action_effects(("alter",), reads=())
        async def bare(action: str) -> dict:
            return {}


# spec: CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020
@pytest.mark.spec("CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020")
def test_only_a_tool_that_honours_a_dry_run_offers_one() -> None:
    offering = {
        tool.name
        for tool in asyncio.run(_server().list_tools())
        if "dry_run" in tool.parameters["properties"]
    }
    assert offering == {
        "repository_manager_bulk_bump",
        "repository_manager_bump_version",
        "repository_manager_update_dependency",
        "rm_gates_xdist_apply",
    }


# spec: CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020
@pytest.mark.spec("CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020")
def test_a_confirmed_change_runs(workspace: Path) -> None:
    created = workspace / "created"
    result = _call("repository_manager_create_project", path=str(created), confirm=True)
    assert result["status"] == "success"
    assert (created / ".git").is_dir()


# spec: CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020
@pytest.mark.spec("CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020")
def test_lease_stage_and_local_commit_need_no_approval(workspace: Path) -> None:
    demo = workspace / "demo"
    leased = _call("rm_worktree_add", meta=None, repo="demo", branch="feat/one")
    assert leased["created"] is True
    checkout = Path(leased["path"])
    assert checkout.is_relative_to(workspace.parent)
    assert _git("branch", "--show-current", cwd=checkout) == "feat/one"
    main = _git("rev-parse", "main", cwd=demo)

    (demo / "new.txt").write_text("new\n")
    staged = _call("repository_manager_add_project", meta=None, path=str(demo))
    assert staged["status"] == "success"
    assert "A  new.txt" in _git("status", "--short", cwd=demo)
    committed = _call(
        "repository_manager_commit_project",
        meta=None,
        message="feat: new",
        path=str(demo),
    )
    assert committed["status"] == "success"
    assert _git("rev-parse", "HEAD^", cwd=demo) == main


# spec: CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020
@pytest.mark.spec("CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020")
def test_lane_env_creates_nothing(workspace: Path) -> None:
    before = sorted(str(p) for p in workspace.rglob("*") if ".git" not in p.parts)
    answer = _call("rm_lane_env", path=str(workspace / "demo"))
    assert answer["ok"] is True
    assert answer["exports"]["TMPDIR"]
    assert before == sorted(
        str(p) for p in workspace.rglob("*") if ".git" not in p.parts
    )


# spec: CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R021
@pytest.mark.spec("CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R021")
def test_workspace_tools_work_on_the_loaded_manifest(workspace: Path) -> None:
    demo = str(workspace / "demo")
    listed = _call("repository_manager_get_workspace_projects")
    assert listed["projects"] == [
        {"name": "demo", "url": PROJECT_URL, "path": demo, "cloned": True}
    ]
    assert _call("rm_workspace_list")["projects"] == listed["projects"]
    assert _call("repository_manager_get_project_map") == {PROJECT_URL: demo}
    assert _call("repository_manager_list_branches") == {"demo": "main"}
    assert _call("rm_workspace_list_branches") == {
        "count": 1,
        "branches": {"demo": "main"},
    }
    (workspace / "demo" / "new.txt").write_text("new\n")
    added = _call("repository_manager_add_projects", meta=None)
    rows = added["result"] if isinstance(added, dict) else added
    assert [row["status"] for row in rows] == ["success"]
    assert "A  new.txt" in _git("status", "--short", cwd=workspace / "demo")


# spec: CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R021
@pytest.mark.spec("CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R021")
@pytest.mark.parametrize("selection", [{"repos": "demo"}, {"fleet": True}])
def test_gate_configuration_tools_take_workspace_names(
    workspace: Path, selection: dict[str, Any]
) -> None:
    audit = _call("rm_gates_audit_fail_fast", **selection)
    assert audit["ok"] is True
    plan = _call("rm_gates_xdist_plan", **selection)
    assert [entry["repo"] for entry in plan["entries"]] == [str(workspace / "demo")]
    applied = _call("rm_gates_xdist_apply", confirm=True, **selection)
    assert (applied["dry_run"], applied["repos_checked"]) == (True, 1)


# spec: CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R021
@pytest.mark.spec("CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R021")
def test_a_worker_registers_with_the_documented_defaults(workspace: Path) -> None:
    registered = _call(
        "rm_remote_workers_register_worker",
        host_id="host:demo",
        inventory_alias="demo",
        repository_roots={"repo:demo": "/srv/demo"},
        confirm=True,
    )
    assert registered["profile_registered"] is True
    received = _call(
        "rm_remote_workers_receive_artifact",
        root=str(workspace.parent / "artifacts"),
        relative_path="a.txt",
        content_base64="YQ==",
        host_id="host:demo",
        source_description="demo",
        confirm=True,
    )
    assert received["reference"]["media_type"] == "application/octet-stream"


# spec: CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R021
@pytest.mark.spec("CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R021")
def test_operations_without_an_effect_are_not_served() -> None:
    names = {tool.name for tool in asyncio.run(_server().list_tools())}
    for name in git_operations.INSTANCE_SETUP:
        assert f"repository_manager_{name}" not in names
    assert "rm_git_raw" not in names
    assert "rm_gates_repos" not in names


# spec: CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R002
@pytest.mark.spec("CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R002")
def test_a_repeated_index_call_gives_the_same_answer(workspace: Path) -> None:
    demo = workspace / "demo"
    (demo / "base.py").write_text("BASE = 1\n")
    _git("add", "base.py", cwd=demo)
    first = _call("index_repository", repository=str(demo))
    (demo / "a.py").write_text("A = 1\n")
    _git("add", "a.py", cwd=demo)
    _git("commit", "-qm", "a", cwd=demo)
    state = first["index_state"]
    answers = [
        _call("index_repository", repository=str(demo), index_state=state)
        for _ in range(2)
    ]
    assert [a["changed_files"] for a in answers] == [["a.py"], ["a.py"]]
    full = _call("index_repository", repository=str(demo))
    assert set(full["changed_files"]) == {
        ".pre-commit-config.yaml",
        "README.md",
        "a.py",
        "base.py",
    }
