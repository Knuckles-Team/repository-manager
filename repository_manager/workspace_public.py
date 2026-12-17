"""The public projection of the canonical workspace manifest.

The canonical manifest is private and complete. The packaged seed is its
public projection: only repositories on the public forge owner, the
subdirectories that still hold something, and the selectors, profiles,
maintenance phases and graph groups that still point to something. A private
entry cannot enter, because it is dropped here before the portable projection
parameterizes anything.
"""

from __future__ import annotations

import copy
from typing import Any

# Public repositories live under this owner on the public forge; everything
# else in the canonical manifest is private and never enters the seed.
PUBLIC_FORGE_OWNER_URL = "https://github.com/Knuckles-Team/"


def _is_public(url: object, owner_url: str) -> bool:
    return isinstance(url, str) and url.strip().startswith(owner_url)


def _name(url: str) -> str:
    return url.strip().rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")


def _prune_node(
    node: dict[str, Any], owner_url: str, parent: tuple[str, ...]
) -> set[str]:
    """Drop private repositories and empty subdirectories; return the kept identifiers."""

    kept: set[str] = set()
    repositories = [
        r for r in node.get("repositories") or [] if _is_public(r.get("url"), owner_url)
    ]
    if "repositories" in node:
        node["repositories"] = repositories
    kept |= {"/".join((*parent, _name(r["url"]))) for r in repositories}
    children = node.get("subdirectories") or {}
    for directory in list(children):
        child_kept = _prune_node(children[directory], owner_url, (*parent, directory))
        if not child_kept:
            del children[directory]
        kept |= child_kept
    if "subdirectories" in node and not children:
        del node["subdirectories"]
    return kept


def _references(names: set[str]) -> set[str]:
    """Identifiers plus the basenames a selector or phase may use for them."""

    return names | {n.rsplit("/", 1)[-1] for n in names}


def _prune_selectors(data: dict[str, Any], kept: set[str]) -> None:
    known = _references(kept)
    selectors = data.get("selectors") or {}
    for name, selector in list(selectors.items()):
        had_include = bool(selector.get("include"))
        for field in ("include", "exclude"):
            if field in selector and "*" not in selector[field]:
                selector[field] = [r for r in selector[field] if r in known]
        if had_include and not selector["include"]:
            del selectors[name]
    for name, profile in list((data.get("profiles") or {}).items()):
        profile["selectors"] = [s for s in profile["selectors"] if s in selectors]
        if not profile["selectors"]:
            del data["profiles"][name]


def _prune_sections(data: dict[str, Any], kept: set[str], owner_url: str) -> None:
    known = _references(kept)
    services = data.get("services")
    if isinstance(services, dict):
        services["items"] = [
            i
            for i in services.get("items") or []
            if _is_public(i.get("url"), owner_url)
        ]
        if not services["items"]:
            del data["services"]
    maintenance = data.get("maintenance")
    if isinstance(maintenance, dict):
        phases = []
        for phase in maintenance.get("phases") or []:
            named = phase.get("projects") or []
            if not named:  # a bulk phase names no project
                phases.append(phase)
                continue
            phase["projects"] = [p for p in named if p in known]
            if phase["projects"]:
                phases.append(phase)
        maintenance["phases"] = phases
    graph = data.get("graph")
    if isinstance(graph, dict):
        selectors = data.get("selectors") or {}
        graph["groups"] = [
            g
            for g in graph.get("groups") or []
            if all(s in selectors for s in g.get("selectors") or [])
        ]


def public_projection(
    data: dict[str, Any], owner_url: str = PUBLIC_FORGE_OWNER_URL
) -> dict[str, Any]:
    """The canonical manifest reduced to what lives on the public forge owner."""

    public = copy.deepcopy(data)
    kept = _prune_node(public, owner_url, ())
    _prune_selectors(public, kept)
    _prune_sections(public, kept, owner_url)
    return public
