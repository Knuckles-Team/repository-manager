"""Source scans over a package: imports and process or listener use."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

from support.imports import import_names

BANNED_OS = {"fork", "forkpty", "system", "popen", "posix_spawn", "posix_spawnp"}


def nodes(package_dir: Path, skip: str = "") -> Iterator[tuple[str, ast.AST]]:
    """Every ``(file name, node)`` of the package sources, except the module ``skip``."""
    for module in sorted(package_dir.rglob("*.py")):
        if module.name != skip:
            for node in ast.walk(ast.parse(module.read_text())):
                yield module.name, node


def where(name: str, node: ast.AST) -> str:
    """``file:line`` of a node."""
    return f"{name}:{getattr(node, 'lineno', 0)}"


def _is_start_name(owner: str, name: str) -> bool:
    if owner == "os":
        return name in BANNED_OS or name.startswith("exec")
    return owner == "asyncio" and name.startswith("create_subprocess")


def process_start(node: ast.AST) -> str | None:
    """A description when the node reaches a process-starting API (call or import)."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        hit = _is_start_name(node.value.id, node.attr)
        return f"{node.value.id}.{node.attr}" if hit else None
    if isinstance(node, ast.ImportFrom) and node.module:
        starts = [a.name for a in node.names if _is_start_name(node.module, a.name)]
        return f"from {node.module} import {starts[0]}" if starts else None
    return None


def banned_import(names: list[str], banned: set[str]) -> str | None:
    """The first banned top-level module among ``names``, or ``None``."""
    return next((n for n in names if n.split(".")[0] in banned), None)


__all__ = ["banned_import", "import_names", "nodes", "process_start", "where"]
