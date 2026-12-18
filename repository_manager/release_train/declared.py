"""The declared dependencies of every workspace package: the one source of release order (RM-RELEASE-R010).

A package is what its own manifest declares: a Python ``pyproject.toml`` (``project.dependencies``, every
optional-dependency extra, and ``build-system.requires``) or a ``package.json`` (``dependencies``,
``peerDependencies``, ``optionalDependencies``). Dependency groups and ``devDependencies`` are read as ``dev``
edges and never gate a release. Nothing else (no phase list, no import scan) contributes an edge.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from packaging.requirements import InvalidRequirement, Requirement

from repository_manager.rollout_refs import normalize

PYTHON = "python"
NODE = "node"
#: Edge kinds that must be satisfied before a package may publish.
GATING = frozenset({"runtime", "optional", "build"})
_NPM_KINDS = {
    "dependencies": "runtime",
    "peerDependencies": "runtime",
    "optionalDependencies": "optional",
    "devDependencies": "dev",
}


@dataclass(frozen=True)
class Need:
    """One declared requirement: ``package`` constrained by ``spec`` (empty: any version)."""

    package: str
    spec: str
    kind: str
    group: str = ""

    @property
    def gating(self) -> bool:
        return self.kind in GATING

    def text(self) -> str:
        return f"{self.package}{self.spec}"


@dataclass(frozen=True)
class Package:
    """One releasable package of one repository."""

    ecosystem: str
    name: str
    version: str
    repo: str
    needs: tuple[Need, ...]

    @property
    def id(self) -> str:
        return f"{self.ecosystem}:{self.name}"


def _requirement(raw: object, kind: str, group: str = "") -> Need | None:
    """One declared requirement string as a ``Need``; anything unreadable is skipped."""
    if not isinstance(raw, str):
        return None
    try:
        req = Requirement(raw)
    except InvalidRequirement:
        return None
    return Need(normalize(req.name), str(req.specifier), kind, group)


def _needs(items: Iterable[object], kind: str, group: str = "") -> list[Need]:
    return [
        n for n in (_requirement(raw, kind, group) for raw in items) if n is not None
    ]


def _table(data: Any, *path: str) -> dict:
    """The nested table at ``path`` of parsed TOML, or an empty one."""
    for key in path:
        data = data.get(key) if isinstance(data, dict) else None
    return data if isinstance(data, dict) else {}


def _groups(table: dict, kind: str) -> list[Need]:
    needs: list[Need] = []
    for group, items in table.items():
        needs += _needs(items if isinstance(items, list) else [], kind, str(group))
    return needs


def _python_needs(data: dict) -> list[Need]:
    project = _table(data, "project")
    return [
        *_needs(project.get("dependencies", []), "runtime"),
        *_groups(_table(project, "optional-dependencies"), "optional"),
        *_needs(_table(data, "build-system").get("requires", []), "build"),
        *_groups(_table(data, "dependency-groups"), "dev"),
    ]


_ASSIGNED = re.compile(r"""^__version__\s*(?::\s*\w+\s*)?=\s*["']([^"']+)["']""", re.M)


def _attr_target(data: dict) -> str:
    """The dotted ``module.__version__`` a setuptools ``attr`` names, or empty."""
    tool = (data.get("tool") or {}).get("setuptools") or {}
    attr = (tool.get("dynamic") or {}).get("version") or {}
    target = attr.get("attr") if isinstance(attr, dict) else None
    return target if isinstance(target, str) else ""


def _attr_version(data: dict, read: Callable[[str], str | None]) -> str:
    """A setuptools ``attr = "pkg.module.__version__"`` read from the module's source text."""
    target = _attr_target(data)
    module = target.rsplit(".", 1)[0].replace(".", "/")
    candidates = [
        f"{root}{module}{tail}"
        for root in ("", "src/")
        for tail in (".py", "/__init__.py")
    ]
    texts = (read(rel) or "" for rel in candidates if target)
    found = (m.group(1) for m in map(_ASSIGNED.search, texts) if m)
    return next(found, "")


def _cargo_version(read: Callable[[str], str | None]) -> str:
    """The version of a compiled Python package whose version is dynamic: its ``Cargo.toml``."""
    try:
        data = tomllib.loads(read("Cargo.toml") or "")
    except tomllib.TOMLDecodeError:
        return ""
    for table in (
        data.get("package") or {},
        (data.get("workspace") or {}).get("package") or {},
    ):
        if isinstance(table.get("version"), str):
            return table["version"]
    return ""


def _python_version(data: dict, read: Callable[[str], str | None]) -> str:
    """The version the package would publish: static, else the bump tool's, else its dynamic source."""
    version = (data.get("project") or {}).get("version")
    if isinstance(version, str) and version:
        return version
    bump = ((data.get("tool") or {}).get("bumpversion") or {}).get("current_version")
    if isinstance(bump, str) and bump:
        return bump
    return _attr_version(data, read) or _cargo_version(read)


def _read_python(
    repo: str, text: str, read: Callable[[str], str | None]
) -> Package | None:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return None
    name = (data.get("project") or {}).get("name")
    if not isinstance(name, str):
        return None
    return Package(
        PYTHON,
        normalize(name),
        _python_version(data, read),
        repo,
        tuple(_python_needs(data)),
    )


def _read_node(
    repo: str, text: str, read: Callable[[str], str | None]
) -> Package | None:
    try:
        data = json.loads(text)
    except ValueError:
        return None
    name = data.get("name") if isinstance(data, dict) else None
    if not isinstance(name, str):
        return None
    needs = [
        Need(dep.lower(), str(spec), kind)
        for table, kind in _NPM_KINDS.items()
        for dep, spec in (data.get(table) or {}).items()
    ]
    return Package(
        NODE, name.lower(), str(data.get("version") or ""), repo, tuple(needs)
    )


def read_repository(repo: str, read: Callable[[str], str | None]) -> list[Package]:
    """The packages one repository declares, read through ``read(relative path) -> text | None``."""
    found: list[Package] = []
    for manifest, reader in (
        ("pyproject.toml", _read_python),
        ("package.json", _read_node),
    ):
        text = read(manifest)
        package = reader(repo, text, read) if text else None
        if package is not None:
            found.append(package)
    return found
