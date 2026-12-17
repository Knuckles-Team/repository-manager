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
from packaging.version import InvalidVersion, Version

from repository_manager.rollout_refs import normalize

DEFAULT_INDEX = "https://pypi.org/pypi"


@dataclass(frozen=True)
class Published:
    """The latest release of a package on the index and what it requires."""

    name: str
    version: str
    requires: tuple[str, ...]
    digests: tuple[str, ...] = ()
    highest: str | None = None
    taken: tuple[str, ...] = ()

    @property
    def numbers(self) -> frozenset[str]:
        """Every final number the index ever served, at least the latest."""

        return frozenset(self.taken or (self.version,))

    @property
    def top(self) -> str:
        """The highest non-yanked final release: what an installer picks."""

        return self.highest or self.version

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


def _finals(document: dict[str, Any]) -> list[tuple[Version, bool]]:
    """Every served final release and whether it is live (not entirely yanked).

    A pre-release is never chosen by an installer, so it neither raises the
    highest nor takes a number a final release may still use.
    """

    out: list[tuple[Version, bool]] = []
    for text, files in (document.get("releases") or {}).items():
        try:
            version = Version(text)
        except InvalidVersion:
            continue
        if files and not (version.is_prerelease or version.is_devrelease):
            out.append((version, not all(f.get("yanked") for f in files)))
    return out


def _releases(
    document: dict[str, Any], latest: str
) -> tuple[str | None, tuple[str, ...]]:
    """The highest non-yanked final release and every final number ever served.

    A yanked release does not raise the highest, but its number stays taken:
    the index refuses to serve it twice.
    """

    finals = _finals(document)
    if not finals:  # no release list in the document: the latest is all we know
        return None, (latest,)
    live = [v for v, ok in finals if ok]
    taken = sorted({v for v, _ in finals})
    return (str(max(live)) if live else None), tuple(str(v) for v in taken)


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
        highest, taken = _releases(document, str(info["version"]))
        found[normalize(name)] = Published(
            normalize(name),
            str(info["version"]),
            tuple(info.get("requires_dist") or ()),
            _digests(document),
            highest,
            taken,
        )

    with cf.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        list(ex.map(one, sorted(set(names))))
    return found, errors
