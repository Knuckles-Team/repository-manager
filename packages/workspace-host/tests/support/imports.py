"""The import walker shared by the host boundary test and the manager boundary test."""

from __future__ import annotations

import ast
from pathlib import Path


def _dynamic_import(node: ast.AST) -> list[str]:
    """The literal module name of an ``importlib.import_module`` call."""
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return []
    if node.func.attr != "import_module" or not node.args:
        return []
    first = node.args[0]
    return [str(first.value)] if isinstance(first, ast.Constant) else []


def import_names(node: ast.AST) -> list[str]:
    """The module names an import node or a literal ``import_module`` call reaches."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.module:
        return [node.module] + [f"{node.module}.{alias.name}" for alias in node.names]
    return _dynamic_import(node)


def offenders(package_dir: Path, forbidden_root: str) -> list[str]:
    """``file:line name`` for every import under ``package_dir`` that reaches ``forbidden_root``."""
    found: list[str] = []
    for module in sorted(package_dir.rglob("*.py")):
        for node in ast.walk(ast.parse(module.read_text())):
            hits = [n for n in import_names(node) if n.split(".")[0] == forbidden_root]
            found += [
                f"{module.name}:{getattr(node, 'lineno', 0)} {hit}" for hit in hits
            ]
    return found


def importers(package_dir: Path, module: str) -> set[str]:
    """The names of the files under ``package_dir`` that import ``module`` or a part of it."""
    found = set()
    for path in package_dir.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names: list[str] = []
            if isinstance(node, ast.ImportFrom):
                names = [f"{node.module}.{a.name}" for a in node.names] + [
                    node.module or ""
                ]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            if any(name == module or name.startswith(module + ".") for name in names):
                found.add(path.name)
    return found
