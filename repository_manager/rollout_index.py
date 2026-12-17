"""The published side of a version: what the package index serves (RM-RELEASE-R014, R019).

A repository's ``main`` can declare a range its latest published release does
not carry: the published artifact has the metadata of the build, not of the
commit. The plan and the drift report therefore read each workspace package's
latest published release and its requirements, a read-only call to the index.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from packaging.requirements import InvalidRequirement, Requirement

from repository_manager.rollout_refs import normalize

DEFAULT_INDEX = "https://pypi.org/pypi"


@dataclass(frozen=True)
class Published:
    """The latest release of a package on the index and what it requires."""

    name: str
    version: str
    requires: tuple[str, ...]
    digests: tuple[str, ...] = ()

    def range_of(self, package: str) -> str | None:
        """The specifier this release declares for ``package`` (runtime requirements only)."""

        for text in self.requires:
            try:
                req = Requirement(text)
            except InvalidRequirement:
                continue
            if normalize(req.name) == normalize(package) and not _is_extra(req):
                return str(req.specifier)
        return None


def _is_extra(req: Requirement) -> bool:
    return bool(req.marker and "extra" in str(req.marker))


def _digests(document: dict[str, Any]) -> tuple[str, ...]:
    """``sha256:<hex>`` of every file of the latest release, sorted."""

    files = document.get("urls") or []
    return tuple(
        sorted(
            f"sha256:{f['digests']['sha256']}"
            for f in files
            if (f.get("digests") or {}).get("sha256")
        )
    )


Fetcher = Callable[[str], dict[str, Any]]


def _fetch_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=30) as response:  # nosec B310 - https index
        return json.loads(response.read())


def fetch_published(
    names: Iterable[str], *, fetch: Fetcher = _fetch_json, jobs: int = 8
) -> tuple[dict[str, Published], dict[str, str]]:
    """Latest release per package; names the index does not know are simply absent."""

    base = os.environ.get("REPOSITORY_MANAGER_INDEX_URL", DEFAULT_INDEX).rstrip("/")
    found: dict[str, Published] = {}
    errors: dict[str, str] = {}

    def one(name: str) -> None:
        try:
            document = fetch(f"{base}/{normalize(name)}/json")
            info = document["info"]
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                errors[name] = f"HTTP {exc.code}"
            return
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"[:160]
            return
        found[normalize(name)] = Published(
            normalize(name),
            str(info["version"]),
            tuple(info.get("requires_dist") or ()),
            _digests(document),
        )

    with cf.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        list(ex.map(one, sorted(set(names))))
    return found, errors
