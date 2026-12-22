"""The free Git command of the connector runs Git and nothing else."""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client, FastMCP
from scion_sdk.mcp.call_context import APPROVAL_META_KEY
from scion_sdk.mcp.tool_surface import register_tool_surface

from repository_manager.api.git_operations import GitOperations
from repository_manager.repository_manager import Git
from repository_manager.served_git import ServedGit, refusal

pytestmark = pytest.mark.spec("CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R022")

REFUSED = (
    # another program, or none
    "",
    "rm -rf .",
    "GIT_SSH_COMMAND=x git fetch origin",
    "git",
    "git 'unclosed",
    "git config core.hooksPath x",
    "git submodule foreach x",
    "git difftool HEAD",
    "git rebase --exec x main",
    "git rebase --exe=x main",
    "git rebase -x x main",
    "git rebase -ix x main",
    "git diff --ext-diff",
    "git log --ext",
    # another repository or a file outside it
    "git -c core.pager=x log",
    "git -C /srv status",
    "git --git-dir=/srv/.git status",
    "git --work-tree /srv status",
    "git diff --no-index a b",
    "git diff /srv/a b",
    "git diff a/../../b c",
    "git log --output=x",
    "git log --outp x",
    # a remote that is an address or starts a program
    "git fetch ext::x",
    "git fetch https://example.org/a.git",
    "git pull /srv/a main",
    "git push git@example.org:a.git main",
    "git fetch --upload-pack=x origin",
    "git fetch --upload-p x origin",
    "git push --receive-pack=x origin main",
    "git push --exec=x origin main",
    "git push --repo=/srv/a",
    # skipped hooks and overwritten branches
    "git commit --no-verify -m x",
    "git commit --no-veri -m x",
    "git commit -n -m x",
    "git commit -anm x",
    "git merge --no-verify topic",
    "git push --no-verify origin main",
    "git push --force origin main",
    "git push --force-with-lease origin main",
    "git push -f origin main",
    "git push -uf origin main",
    "git push --mirror origin",
    "git push origin +main",
)

ADMITTED = (
    "git status --short",
    "git log --oneline -n 5 main..topic",
    "git diff --stat HEAD~1 -- src/a.py",
    "git add -- a.py",
    "git commit -am 'no news'",
    "git commit -mnew",
    "git commit -m 'fix: run a::b'",
    "git checkout -b topic",
    "git rebase main",
    "git fetch --prune origin",
    "git pull --ff-only origin main",
    "git push -u origin topic",
    "git push origin v1.0.0",
)


def _git(*args: str, cwd: Path) -> str:
    done = subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """A checkout whose commit hook refuses every commit."""
    root = tmp_path / "demo"
    root.mkdir()
    _git("init", "-q", "-b", "main", cwd=root)
    _git("config", "user.email", "dev@example.org", cwd=root)
    _git("config", "user.name", "dev", cwd=root)
    (root / "a.txt").write_text("a\n")
    _git("add", "a.txt", cwd=root)
    _git("commit", "-qm", "base", cwd=root)
    hook = root / ".git" / "hooks" / "pre-commit"
    hook.parent.mkdir(exist_ok=True)
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    return root


def _served(checkout: Path, command: str) -> Any:
    server: FastMCP = FastMCP("fixture")
    register_tool_surface(
        server,
        client_cls=GitOperations,
        get_client=lambda: ServedGit(Git(path=str(checkout.parent))),
        service="repository-manager",
    )

    async def run() -> Any:
        async with Client(server) as client:
            result = await client.call_tool(
                "repository_manager_git_action",
                {"command": command, "path": str(checkout), "confirm": True},
                meta={APPROVAL_META_KEY: "test"},
                raise_on_error=False,
            )
            return "".join(getattr(block, "text", "") for block in result.content)

    return asyncio.run(run())


# spec: CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R022
@pytest.mark.parametrize("command", REFUSED)
def test_a_command_beyond_the_repository_is_refused(command: str) -> None:
    assert refusal(command)


# spec: CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R022
@pytest.mark.parametrize("command", ADMITTED)
def test_a_working_command_is_admitted(command: str) -> None:
    assert refusal(command) is None


# spec: CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R022
def test_the_served_tool_refuses_before_anything_runs(checkout: Path) -> None:
    head = _git("rev-parse", "HEAD", cwd=checkout)
    marker = checkout / "ran"
    (checkout / "a.txt").write_text("b\n")
    for command in (
        "git commit --no-verify -am skipped",
        f"git -c alias.x='!touch {marker}' x",
        f"git fetch 'ext::touch {marker}'",
        f"touch {marker}",
    ):
        assert "COMMAND_REFUSED" in _served(checkout, command)
    assert _git("rev-parse", "HEAD", cwd=checkout) == head
    assert not marker.exists()


# spec: CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R022
def test_the_served_tool_runs_a_working_command(checkout: Path) -> None:
    (checkout / "b.txt").write_text("b\n")
    assert "b.txt" in _served(checkout, "git status --short")
    _served(checkout, "git add b.txt")
    assert _git("status", "--short", cwd=checkout) == "A  b.txt"
