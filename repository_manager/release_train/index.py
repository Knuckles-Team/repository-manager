"""The versions each package already has on its index, for the dependency guard (RM-RELEASE-R011)."""

from __future__ import annotations

import os
import urllib.error
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from repository_manager.release_train.declared import NODE, PYTHON
from repository_manager.rollout_index import DEFAULT_INDEX, _fetch_json
from repository_manager.rollout_refs import normalize

NPM_REGISTRY = "https://registry.npmjs.org"


def published_versions(
    ids: Iterable[str], fetch: Callable[[str], dict[str, Any]] = _fetch_json
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Package id -> every version on its index; an unknown package has none; an unreachable index is reported."""
    found: dict[str, list[str]] = {}
    errors: dict[str, str] = {}
    py_base = os.environ.get("REPOSITORY_MANAGER_INDEX_URL", DEFAULT_INDEX).rstrip("/")
    for pid in sorted(set(ids)):
        ecosystem, name = pid.split(":", 1)
        url = (
            f"{py_base}/{normalize(name)}/json"
            if ecosystem == PYTHON
            else f"{NPM_REGISTRY}/{name.replace('/', '%2F')}"
        )
        key = "releases" if ecosystem == PYTHON else "versions"
        try:
            document = fetch(url)
            found[pid] = sorted(str(v) for v in document.get(key, {}))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                found[pid] = []
            else:
                errors[pid] = f"HTTP {exc.code}"
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            errors[pid] = f"{type(exc).__name__}: {exc}"[:160]
    return found, errors


def offline(ids: Iterable[str]) -> tuple[Mapping[str, list[str]], dict[str, str]]:
    return {}, {}


__all__ = ["NODE", "PYTHON", "offline", "published_versions"]
