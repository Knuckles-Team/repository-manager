"""Read every workspace package: the manifest names the repositories, each repository declares its packages."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import yaml

from repository_manager.release_train.declared import Package, read_repository


def repository_identifiers(manifest: dict[str, Any]) -> list[str]:
    """Every ``repositories`` entry of a workspace manifest as ``subdirectory/.../name``."""

    def walk(node: Any, parent: tuple[str, ...]) -> Iterator[str]:
        if not isinstance(node, dict):
            return
        for repo in node.get("repositories") or []:
            match = re.search(r"/([^/]+?)(?:\.git)?/?$", str(repo.get("url", "")))
            if match:
                yield "/".join((*parent, match.group(1)))
        for key, child in (node.get("subdirectories") or {}).items():
            yield from walk(child, (*parent, str(key)))

    return sorted(set(walk(manifest, ())))


def filesystem_reader(root: Path, identifier: str) -> Callable[[str], str | None]:
    base = root / identifier

    def read(rel: str) -> str | None:
        try:
            return (base / rel).read_text(encoding="utf-8")
        except OSError:
            return None

    return read


def git_reader(root: Path, identifier: str) -> Callable[[str], str | None]:
    """Read each file at the tip of the repository's default branch on the remote, never the working tree."""
    base = root / identifier

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # nosec B603 B607 -- fixed argv, no shell
            ["git", "-C", str(base), *args], capture_output=True, text=True, check=False
        )

    head = git("symbolic-ref", "--short", "refs/remotes/origin/HEAD").stdout.strip()
    ref = (
        head
        if head and git("rev-parse", "--verify", "-q", head).returncode == 0
        else "origin/main"
    )

    def read(rel: str) -> str | None:
        result = git("show", f"{ref}:{rel}")
        return result.stdout if result.returncode == 0 else None

    return read


def read_workspace(
    manifest_path: Path,
    root: Path,
    reader: Callable[[Path, str], Callable[[str], str | None]] = filesystem_reader,
) -> list[Package]:
    """All packages of every checked-out manifest repository."""
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    packages: list[Package] = []
    for identifier in repository_identifiers(manifest):
        packages.extend(read_repository(identifier, reader(root, identifier)))
    return packages


def manifest_phases(manifest_path: Path) -> list[dict[str, Any]]:
    """The ``maintenance.phases`` list of a workspace manifest."""
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    return list((manifest.get("maintenance") or {}).get("phases") or [])
