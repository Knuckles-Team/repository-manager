"""Real git fixtures for the workspace checkout and version control tests."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from repository_manager.lane_registry import FakeDurableLaneAuthority, LaneRegistry
from repository_manager.workspace_checkout import CheckoutSettings, WorkspaceCheckouts


class RealGit:
    """The surface the worktree manager uses, over real git subprocesses."""

    def __init__(self, workspace: str, project_map: dict[str, str]) -> None:
        self.path = workspace
        self.project_map = project_map

    def git_action(
        self,
        command: str,
        path: str | None = None,
        quiet: bool = False,
        env: dict[str, str] | None = None,
        timeout: int = 1800,
        raw_output: bool = False,
    ) -> SimpleNamespace:
        del quiet, env, timeout, raw_output
        done = subprocess.run(
            command,
            shell=True,
            cwd=path or self.path,
            capture_output=True,
            text=True,
            check=False,
        )
        out = (done.stdout + done.stderr).strip()
        failed = done.returncode != 0
        return SimpleNamespace(
            status="error" if failed else "success",
            data=out,
            error=SimpleNamespace(message=out, code=done.returncode)
            if failed
            else None,
            metadata=SimpleNamespace(return_code=done.returncode),
        )


def git(args: str, cwd: str | Path) -> str:
    """Run one git command line and return its output."""
    done = subprocess.run(
        f"git {args}",
        shell=True,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def make_repository(tmp_path: Path, files: dict[str, str] | None = None) -> Path:
    """A canonical checkout named ``proj`` on ``main`` with one commit."""
    repo = tmp_path / "workspace" / "proj"
    repo.mkdir(parents=True)
    git("init -q -b main", repo)
    git("config user.email t@t.io", repo)
    git("config user.name t", repo)
    for name, text in (files or {"a.txt": "one\ntwo\nthree\n"}).items():
        (repo / name).write_text(text)
    git("add -A", repo)
    git("commit -q -m init", repo)
    return repo


def make_service(
    tmp_path: Path,
    repo: Path,
    kind: str = "local",
    clock: Callable[[], datetime] | None = None,
) -> WorkspaceCheckouts:
    """A service over a fake durable authority and a tenant root under ``tmp_path``."""
    registry = LaneRegistry(":memory:", authority=FakeDurableLaneAuthority())
    fake = RealGit(str(repo.parent), {"x": str(repo)})
    settings = CheckoutSettings(kind, str(tmp_path / "tenants"))
    return WorkspaceCheckouts(fake, registry, settings, clock)
