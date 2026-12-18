"""Dependency-readiness gate — is every declared intra-fleet constraint installable?

CONCEPT:RM-DEP-READY

The problem this closes: an intra-fleet dependency constraint that no published
version satisfies (on 2026-08-12 PyPI held only ``medulla==2.23.0`` while
``scion-sdk`` required ``>=2.23.2``) — an unsatisfiable constraint nothing
in this fleet detected.

``check_tree`` reads *one repo's own* declared dependencies (``pyproject.toml``),
keeps only the ones naming another fleet package, and checks each declared
constraint against the configured index. It is wired into
``.pre-commit-config.yaml`` at the ``manual`` stage and run explicitly during a
release. Routine pushes do not query an external package index.

Design (CONCEPT:RM-DEP-READY pluggable-backend). ``IndexBackend`` is a two-method
protocol; :class:`PyPISimpleIndexBackend` is the default implementation over the
PEP 503/691 Simple Repository API — the SAME protocol pip/uv themselves resolve
against, so it works unmodified against pypi.org, a GitLab PyPI package-registry
proxy, devpi, or any other PEP 503-compliant private index without any
``pypi.org``-specific code. A container-registry or GitLab generic-package
backend for other artifact kinds is a second class implementing the same
protocol — nothing else here changes.

Fail-closed, with one loud, audited escape hatch (never a silent skip). An
index that cannot be reached is reported distinctly from a package the index
has genuinely never heard of, which is distinct again from "reachable, package
known, but no published version satisfies the constraint" — three different
problems needing three different remediations. Setting
``RM_DEPENDENCY_READINESS_OVERRIDE_REASON`` to a non-empty human reason bypasses
a failing check but never silently: the override is printed in a loud banner
and appended to an audit log (:func:`_record_override`) every time it fires, so
pushing a fix to a repo whose own dependency is temporarily unpublished is never
permanently blocked, and the bypass is never invisible.

Wheel availability:

* **The wheel rule** (pipelines ``PIPE-RELEASE-R008``; :class:`AvailableVersions`,
  :data:`CheckStatus`). Consumers install wheels only, so a version counts as
  available when the index holds a wheel compatible with the target
  interpreter or platform. A missing sdist on such a version is the advisory
  ``"sdist_missing"`` on a satisfied check, never a failure. A version with
  only an sdist fails as ``"source_only"`` and one with no compatible wheel
  fails as ``"no_compatible_wheel"``, unless the consumer names the package in
  ``[tool.pipelines] allow-source-build`` (then an sdist counts).
  ``"partial_publish"`` is a distinct, transient failure reported only while
  the forge says that version's release run is still queued or in progress
  (:func:`forge_release_run_probe`). Once the run has concluded, or when the
  forge cannot say, the version is judged by the rule above. This replaces
  an earlier rule that treated any version lacking either a wheel or an sdist
  as mid-publish; a wheel-only release then failed forever.

Also: when yanked versions were excluded from a match that WOULD otherwise
have satisfied the specifier, :func:`check_constraint` reports them in
``yanked_but_would_match`` and folds them into the ``"unsatisfied"`` detail
line, so that verdict is explicable rather than a bare "nothing available".
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess  # fixed argv only, never shell=True
import sys
import time
import tomllib
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import requests  # transitively pinned by scion-sdk>=2.0.0 (requests>=2.34.2)
import yaml
from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import Tag, sys_tags
from packaging.utils import (
    InvalidSdistFilename,
    InvalidWheelFilename,
    canonicalize_name,
    parse_sdist_filename,
    parse_wheel_filename,
)
from packaging.version import InvalidVersion, Version

# repository_manager.forge_status is a sibling module in this same package --
# not a second optional-import guard here (it has no hard external deps of
# its own; ITS optional forge clients are guarded inside it).
from repository_manager import forge_status
from repository_manager.release_validation import (
    release_repository_name,
    repository_name,
)

logger = logging.getLogger(__name__)

__all__ = [
    "OVERRIDE_ENV_VAR",
    "DEFAULT_INDEX_URL",
    "HOOK_ID",
    "NON_PACKAGE_SUBDIRECTORY_KEYS",
    "AvailableVersions",
    "ConstraintCheck",
    "InvalidDependencyMetadata",
    "ReadinessReport",
    "IndexBackend",
    "IndexQueryError",
    "IndexUnreachableError",
    "PackageUnknownError",
    "PyPISimpleIndexBackend",
    "ReleaseRunProbe",
    "SDIST_MISSING",
    "allow_source_build",
    "forge_release_run_probe",
    "target_tags",
    "resolve_index_urls",
    "fleet_package_names",
    "declared_fleet_constraints",
    "hook_declared",
    "check_constraint",
    "check_tree",
    "dispatch",
    "main",
]

#: The PEP 503/691 Simple Repository API root every unconfigured repo resolves
#: against — pip/uv's own default. Never assumed when a repo configures its own.
DEFAULT_INDEX_URL = "https://pypi.org/simple"

_SIMPLE_JSON_ACCEPT = "application/vnd.pypi.simple.v1+json"
_MAX_GATE_WAIT_MINUTES = 1440.0

#: The one explicit, loud, auditable escape hatch (never a silent `--no-verify`
#: substitute). Value is the human-readable reason and must be non-empty.
OVERRIDE_ENV_VAR = "RM_DEPENDENCY_READINESS_OVERRIDE_REASON"

#: The pre-commit hook id Layer 1 registers itself under (see
#: ``.pre-commit-config.yaml`` and ``scripts/sweep_dependency_readiness_hook.py``).
#: :func:`hook_declared` probes for it, so the hook's own
#: identity is declared in exactly one place.
HOOK_ID = "dependency-readiness"

#: Files a repo's own dependencies are declared in, checked in order.
_PYPROJECT_NAME = "pyproject.toml"


# --------------------------------------------------------------------------- #
# Errors — distinguish "index unreachable" from "index reached, package/version
# absent" so the printed message always names the right remediation.
# --------------------------------------------------------------------------- #


class IndexQueryError(Exception):
    """Base class for a failed availability query."""


class IndexUnreachableError(IndexQueryError):
    """Network/DNS/TLS/timeout/5xx/malformed-response — the index itself could
    not be queried, so nothing can be said about the package. Remediation:
    check connectivity / index configuration / retry."""


class PackageUnknownError(IndexQueryError):
    """The index was reached and has no record of this package name (HTTP
    404). Remediation: check the package name / whether it was ever published
    to *this* index."""


# --------------------------------------------------------------------------- #
# The pluggable artifact-availability predicate.
# --------------------------------------------------------------------------- #


@dataclass
class AvailableVersions:
    """What one index says is installable for one package, right now.

    A version counts as available when the index holds a non-yanked wheel
    that is compatible with the target interpreter or platform (pipelines
    ``PIPE-RELEASE-R008``). Consumers install wheels only, so an sdist never
    makes a version available by itself. The buckets:

    * ``versions``/``latest`` -- versions with a compatible wheel.
    * ``sdist_missing_versions`` -- the subset of ``versions`` that has no
      sdist. That is an advisory (``sdist_missing``), never a failure.
    * ``source_only_versions`` -- a non-yanked sdist but no compatible wheel.
      This is available only to a consumer that lists the package in its
      ``[tool.pipelines] allow-source-build``.
    * ``incompatible_versions`` -- wheels only, none compatible with the
      target, and no sdist.
    * ``yanked_versions`` -- every file for the version is yanked (PEP 592).
      Surfaced by name when it would otherwise have satisfied a constraint
      (see :func:`check_constraint`'s ``yanked_but_would_match``).
    """

    package: str
    index_url: str
    versions: list[str] = field(default_factory=list)  # sorted ascending
    latest: str | None = None
    sdist_missing_versions: list[str] = field(default_factory=list)
    source_only_versions: list[str] = field(default_factory=list)
    incompatible_versions: list[str] = field(default_factory=list)
    yanked_versions: list[str] = field(default_factory=list)  # sorted ascending


class IndexBackend(Protocol):
    """Pluggable artifact-index backend (CONCEPT:RM-DEP-READY pluggable-backend).

    PyPI is one implementation, not the interface: a container registry or the
    GitLab generic/package registry implements the same two-method contract.
    """

    def available_versions(
        self, package: str, *, index_url: str, timeout: float
    ) -> AvailableVersions:
        """Return every version of ``package`` installable from ``index_url``.

        Raises :class:`IndexUnreachableError` when the index itself could not
        be queried, or :class:`PackageUnknownError` when it was reached but
        has no record of ``package``. Never returns an empty
        :class:`AvailableVersions` to mean either of those — an empty
        ``versions`` list means "index reached, package known, zero
        installable releases" (e.g. every release yanked).
        """
        ...


def _version_from_filename(
    filename: str,
) -> tuple[str, frozenset[Tag] | None] | None:
    """``(version, wheel_tags)`` parsed from one Simple-API filename.

    ``wheel_tags`` is ``None`` for an sdist. Returns ``None`` when the
    filename is neither a wheel nor an sdist this parser recognizes (e.g. a
    legacy ``.egg``); such files are skipped, never mis-attributed.
    """
    try:
        _, version = parse_sdist_filename(filename)
        return str(version), None
    except InvalidSdistFilename:
        pass
    try:
        _, version, _, tags = parse_wheel_filename(filename)
        return str(version), frozenset(tags)
    except InvalidWheelFilename:
        return None


def target_tags() -> frozenset[Tag]:
    """The wheel tags the running (target) interpreter and platform accept."""
    return frozenset(sys_tags())


@dataclass
class _VersionFiles:
    """Per-version file-kind/yanked summary — see :func:`_version_file_summary`."""

    has_compatible_wheel: bool = False
    has_wheel: bool = False
    has_sdist: bool = False
    saw_file: bool = False
    saw_non_yanked: bool = False

    def record(
        self, wheel_tags: frozenset[Tag] | None, supported: frozenset[Tag]
    ) -> None:
        """Count one non-yanked file: an sdist (``None``) or a tagged wheel."""
        self.saw_non_yanked = True
        if wheel_tags is None:
            self.has_sdist = True
            return
        self.has_wheel = True
        self.has_compatible_wheel |= not wheel_tags.isdisjoint(supported)

    @property
    def available(self) -> bool:
        """A non-yanked wheel compatible with the target exists."""
        return self.has_compatible_wheel

    @property
    def sdist_missing(self) -> bool:
        """Available, but no sdist: the ``sdist_missing`` advisory."""
        return self.available and not self.has_sdist

    @property
    def source_only(self) -> bool:
        """An sdist but no compatible wheel: needs ``allow-source-build``."""
        return self.has_sdist and not self.has_compatible_wheel

    @property
    def incompatible(self) -> bool:
        """Wheels only, none compatible with the target, and no sdist."""
        return self.has_wheel and not self.has_compatible_wheel and not self.has_sdist

    @property
    def all_yanked(self) -> bool:
        return self.saw_file and not self.saw_non_yanked


def _version_file_summary(
    data: dict[str, Any], supported_tags: frozenset[Tag] | None = None
) -> dict[str, _VersionFiles]:
    """Per-version wheel/sdist/yanked summary parsed from one Simple-API
    ``files`` list, in one pass.

    A wheel counts as compatible when one of its tags is in
    ``supported_tags`` (default: :func:`target_tags`). Per-file ``yanked``
    status (PEP 592) wins over anything else: a yanked file never counts.
    Returns an empty dict when ``files`` parses to nothing usable (e.g. a
    minimal PEP 691 response with no ``files`` key);
    :meth:`PyPISimpleIndexBackend.available_versions` then falls back to the
    top-level ``versions`` field, so a working index is never reported as
    empty just because this parser couldn't read filenames.
    """
    supported = target_tags() if supported_tags is None else supported_tags
    per_version: dict[str, _VersionFiles] = {}
    for entry in data.get("files", []) or []:
        filename = entry.get("filename", "")
        parsed = _version_from_filename(filename)
        if parsed is None:
            continue
        version, wheel_tags = parsed
        bucket = per_version.setdefault(version, _VersionFiles())
        bucket.saw_file = True
        if bool(entry.get("yanked")):
            continue
        bucket.record(wheel_tags, supported)
    return per_version


def _fetch_simple_json(
    package: str, index_url: str, url: str, timeout: float
) -> dict[str, Any]:
    try:
        resp = requests.get(
            url, timeout=timeout, headers={"Accept": _SIMPLE_JSON_ACCEPT}
        )
    except requests.RequestException as exc:
        raise IndexUnreachableError(
            f"could not reach index {index_url!r} for package {package!r}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    if resp.status_code == 404:
        raise PackageUnknownError(
            f"index {index_url!r} has no record of package {package!r} "
            f"(HTTP 404 at {url})"
        )
    if resp.status_code == 429 or resp.status_code >= 500:
        raise IndexUnreachableError(
            f"index {index_url!r} returned HTTP {resp.status_code} for "
            f"{package!r} (server/rate-limit error, not a version-absent verdict)"
        )
    if resp.status_code != 200:
        raise IndexUnreachableError(
            f"index {index_url!r} returned unexpected HTTP {resp.status_code} "
            f"for {package!r}"
        )

    try:
        return resp.json()
    except ValueError as exc:
        raise IndexUnreachableError(
            f"index {index_url!r} returned a non-JSON Simple-API response "
            f"for {package!r}: {exc}"
        ) from exc


def _available_versions_from_fallback(
    data: dict[str, Any], package: str, index_url: str
) -> AvailableVersions:
    # No `files` to parse (e.g. a minimal PEP 691 response) -- fall back to
    # the top-level `versions` field, same as the function this replaced
    # always did. Wheel/sdist completeness cannot be determined from this
    # field alone, so every listed version is treated as fully installable
    # rather than silently reported as empty -- a working index must never
    # look like a dead one.
    fallback: list[Version] = []
    for raw in data.get("versions") or []:
        try:
            fallback.append(Version(raw))
        except InvalidVersion:
            continue
    fallback.sort()
    return AvailableVersions(
        package=package,
        index_url=index_url,
        versions=[str(v) for v in fallback],
        latest=str(fallback[-1]) if fallback else None,
    )


def _sorted_versions(
    summary: dict[str, _VersionFiles], keep: Callable[[_VersionFiles], bool]
) -> list[str]:
    found: list[Version] = []
    for raw, info in summary.items():
        if not keep(info):
            continue
        try:
            found.append(Version(raw))
        except InvalidVersion:
            continue
    return [str(v) for v in sorted(found)]


def _available_versions_from_summary(
    summary: dict[str, _VersionFiles], package: str, index_url: str
) -> AvailableVersions:
    available = _sorted_versions(summary, lambda info: info.available)
    return AvailableVersions(
        package=package,
        index_url=index_url,
        versions=available,
        latest=available[-1] if available else None,
        sdist_missing_versions=_sorted_versions(
            summary, lambda info: info.sdist_missing
        ),
        source_only_versions=_sorted_versions(summary, lambda info: info.source_only),
        incompatible_versions=_sorted_versions(summary, lambda info: info.incompatible),
        yanked_versions=_sorted_versions(summary, lambda info: info.all_yanked),
    )


class PyPISimpleIndexBackend:
    """Default :class:`IndexBackend` — the PEP 503/691 Simple Repository API.

    This is the protocol pip/uv themselves speak for ``--index-url`` /
    ``--extra-index-url`` resolution, so it needs no PyPI-specific handling to
    also work against a GitLab PyPI package-registry proxy, devpi, or any other
    compliant private index — only the base URL differs, and that is resolved
    by :func:`resolve_index_urls`, never hardcoded here.

    ``supported_tags`` selects the target interpreter/platform whose wheels
    count as compatible; the default is the running interpreter's.
    """

    def __init__(self, supported_tags: Iterable[Tag] | None = None) -> None:
        self.supported_tags = (
            frozenset(supported_tags) if supported_tags is not None else None
        )

    def available_versions(
        self, package: str, *, index_url: str, timeout: float = 10.0
    ) -> AvailableVersions:
        name = canonicalize_name(package)
        url = f"{index_url.rstrip('/')}/{name}/"
        data = _fetch_simple_json(package, index_url, url, timeout)
        summary = _version_file_summary(data, self.supported_tags)
        if not summary:
            return _available_versions_from_fallback(data, package, index_url)
        return _available_versions_from_summary(summary, package, index_url)


# --------------------------------------------------------------------------- #
# Index resolution — honor the index the repo actually resolves against,
# never a hardcoded pypi.org.
# --------------------------------------------------------------------------- #


def _add_index_url(urls: list[str], value: str | None) -> None:
    if value and value not in urls:
        urls.append(value)


def _collect_env_index_urls(urls: list[str]) -> None:
    _add_index_url(urls, os.environ.get("UV_INDEX_URL"))
    for extra in (os.environ.get("UV_EXTRA_INDEX_URL") or "").split():
        _add_index_url(urls, extra)
    _add_index_url(urls, os.environ.get("PIP_INDEX_URL"))
    for extra in (os.environ.get("PIP_EXTRA_INDEX_URL") or "").split():
        _add_index_url(urls, extra)


def _load_pyproject_uv_config(repo_path: str | Path) -> dict[str, Any]:
    pyproject = Path(repo_path) / _PYPROJECT_NAME
    if not pyproject.exists():
        return {}
    try:
        with pyproject.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    return (data.get("tool") or {}).get("uv") or {}


def _collect_pyproject_index_urls(urls: list[str], repo_path: str | Path) -> None:
    uv_cfg = _load_pyproject_uv_config(repo_path)
    index_entries = uv_cfg.get("index") or []
    default_entries = [e for e in index_entries if e.get("default")]
    other_entries = [e for e in index_entries if not e.get("default")]
    for entry in (*default_entries, *other_entries):
        _add_index_url(urls, entry.get("url"))
    _add_index_url(urls, uv_cfg.get("index-url"))
    for extra in uv_cfg.get("extra-index-url") or []:
        _add_index_url(urls, extra)


def resolve_index_urls(repo_path: str | Path) -> list[str]:
    """The index URL(s) ``repo_path`` actually resolves dependencies against.

    Precedence (highest first), matching uv's/pip's own resolution order:

    1. ``UV_INDEX_URL`` / ``UV_EXTRA_INDEX_URL`` env vars (space-separated for
       the extra var).
    2. ``PIP_INDEX_URL`` / ``PIP_EXTRA_INDEX_URL`` env vars.
    3. ``[[tool.uv.index]]`` entries in the repo's own ``pyproject.toml`` — the
       entry marked ``default = true`` first, then declaration order.
    4. ``[tool.uv] index-url`` / ``extra-index-url`` (the older single-key form).
    5. :data:`DEFAULT_INDEX_URL` (pypi.org) — the true fallback, used only when
       nothing above configures anything, never assumed up front.

    Always returns at least one URL (the default). Order is resolution order:
    callers should stop at the first index reporting the package known.
    """
    urls: list[str] = []
    _collect_env_index_urls(urls)
    _collect_pyproject_index_urls(urls, repo_path)
    _add_index_url(urls, DEFAULT_INDEX_URL)
    return urls


# --------------------------------------------------------------------------- #
# Fleet scope — which declared dependency names are THIS fleet, derived from
# the workspace manifest, never a hardcoded au/eg pair.
# --------------------------------------------------------------------------- #


#: Top-level ``subdirectories`` keys the canonical manifest itself documents as
#: NOT PyPI-publishable Python packages — container/base-image build
#: definitions and containerized service stacks (see the workspace root
#: ``AGENTS.md`` navigation table: "``images/`` — 55 base-image build
#: definitions", "``services/`` — 141 containerized service stacks"). This is
#: the manifest's OWN structural taxonomy (package tree vs. infra trees), not
#: a hardcoded package name or pair — it is what stops an infra repo (e.g. a
#: Docker Swarm stack named identically to an unrelated third-party PyPI
#: package, such as a ``services/langfuse`` compose stack colliding with the
#: third-party ``langfuse`` SDK) from being mistaken for a fleet-published
#: package this gate should hold to a version constraint.
#:
#: This is the one shared definition of "package tree vs. infra tree".
NON_PACKAGE_SUBDIRECTORY_KEYS = frozenset({"images", "services"})


@dataclass(frozen=True)
class InvalidDependencyMetadata:
    """Typed blocking state for unreadable or malformed dependency metadata."""

    declared_by: str
    detail: str


_MANIFEST_ENV_ORIGIN = re.compile(
    r"^\$(?:\{[A-Za-z_][A-Za-z0-9_]*\}|[A-Za-z_][A-Za-z0-9_]*)(?P<path>/.*)$"
)
_MISSING = object()
# PEP 508 distribution-name syntax.
_DISTRIBUTION_NAME = re.compile(
    r"^([A-Z0-9]|[A-Z0-9][A-Z0-9._-]*[A-Z0-9])$", re.IGNORECASE
)
# A GitHub Pages site repository (``<owner>.github.io``) publishes a site, never a distribution.
_PAGES_SITE = re.compile(r"[a-z0-9-]+\.github\.io")


def _path_has_symlink_component(path: Path) -> bool:
    """Detect leaf, ancestor, and broken symlink components without resolving."""
    return any(item.is_symlink() for item in (path, *path.parents))


def _invalid_manifest(manifest: Path, detail: str) -> InvalidDependencyMetadata:
    return InvalidDependencyMetadata(
        declared_by=str(manifest),
        detail=f"workspace manifest is malformed: {detail}",
    )


def _fleet_repository_name(url: str) -> str:
    """Return a repository's fleet name from a canonical manifest URL.

    A canonical URL whose ASCII basename cannot be a Python distribution name
    at all (for example the organization ``.github`` repository or a ``<owner>.github.io`` site) is still a
    valid manifest entry; it simply can never be the target of an intra-fleet
    dependency. A name that looks like a distribution but is not normalized,
    and any non-canonical URL, still raises ``ValueError``.
    """
    try:
        return release_repository_name(url)
    except ValueError:
        name = repository_name(url)
        if not name.isascii() or (
            _DISTRIBUTION_NAME.fullmatch(name) and not _PAGES_SITE.fullmatch(name)
        ):
            raise
        return name


def _manifest_repository_name(
    value: object, manifest: Path
) -> str | InvalidDependencyMetadata:
    """Derive one fleet name through the strict canonical URL validator.

    The packaged manifest intentionally permits an unresolved ``$ORIGIN``
    prefix for hook environments. Only that exact, path-preserving form is
    substituted with a neutral authority; every other URL is validated as-is.
    """
    if type(value) is not str or not value or value != value.strip():
        return _invalid_manifest(manifest, "repository url must be a non-empty string")
    raw = value
    try:
        return _fleet_repository_name(raw)
    except ValueError as exc:
        match = _MANIFEST_ENV_ORIGIN.fullmatch(raw)
        if match is None:
            return _invalid_manifest(
                manifest, f"repository url is invalid: {type(exc).__name__}"
            )
        try:
            return _fleet_repository_name(
                f"https://manifest.invalid{match.group('path')}"
            )
        except ValueError as substituted_exc:
            return _invalid_manifest(
                manifest,
                f"repository url is invalid: {type(substituted_exc).__name__}",
            )


@dataclass(frozen=True)
class _ManifestRepository:
    """One manifest repository entry and where the manifest nests it.

    ``identifier`` is the workspace-relative checkout path the manifest implies
    (``agent-packages/agents/github-agent``); ``parent`` is the immediate
    subdirectory name (``""`` for a top-level repository).
    """

    identifier: str
    name: str
    parent: str


def _collect_manifest_repositories(
    node: dict[str, Any],
    parents: tuple[str, ...],
    found: list[_ManifestRepository],
    manifest: Path,
) -> InvalidDependencyMetadata | None:
    repositories = node.get("repositories", _MISSING)
    if repositories is _MISSING:
        repositories = []
    if type(repositories) is not list:
        return _invalid_manifest(manifest, "repositories must be a list")
    for repo in repositories:
        if type(repo) is not dict:
            return _invalid_manifest(manifest, "repository entries must be tables")
        name = _manifest_repository_name(repo.get("url"), manifest)
        if isinstance(name, InvalidDependencyMetadata):
            return name
        found.append(
            _ManifestRepository(
                identifier="/".join((*parents, name)),
                name=name,
                parent=parents[-1] if parents else "",
            )
        )
    return None


def _walk_manifest_repositories_strict(
    node: Any,
    found: list[_ManifestRepository],
    *,
    manifest: Path,
    skip_keys: frozenset[str] = frozenset(),
    parents: tuple[str, ...] = (),
) -> InvalidDependencyMetadata | None:
    """The ONE strict manifest walker."""
    if type(node) is not dict:
        return _invalid_manifest(manifest, "subdirectories entries must be tables")
    collected = _collect_manifest_repositories(node, parents, found, manifest)
    if collected is not None:
        return collected
    subdirectories = node.get("subdirectories", _MISSING)
    if subdirectories is _MISSING:
        subdirectories = {}
    if type(subdirectories) is not dict:
        return _invalid_manifest(manifest, "subdirectories must be a table")
    for key, sub in subdirectories.items():
        if type(key) is not str:
            return _invalid_manifest(manifest, "subdirectory names must be strings")
        if key in skip_keys:
            continue
        walked = _walk_manifest_repositories_strict(
            sub,
            found,
            manifest=manifest,
            skip_keys=skip_keys,
            parents=(*parents, key),
        )
        if walked is not None:
            return walked
    return None


def _repository_names(repositories: list[_ManifestRepository]) -> set[str]:
    return {repository.name for repository in repositories}


def _walk_manifest_repo_names(
    node: Any,
    names: set[str],
    *,
    manifest: Path,
    skip_keys: frozenset[str] = frozenset(),
) -> InvalidDependencyMetadata | None:
    """Walk the manifest through the strict shape-validating implementation."""
    found: list[_ManifestRepository] = []
    walked = _walk_manifest_repositories_strict(
        node,
        found,
        manifest=manifest,
        skip_keys=skip_keys,
    )
    names.update(_repository_names(found))
    return walked


def _load_manifest_table(
    path: Path,
) -> dict[str, Any] | InvalidDependencyMetadata | None:
    """Read the manifest document; ``None`` means the file does not exist."""
    if _path_has_symlink_component(path):
        return _invalid_manifest(
            path, "manifest must not be a symlink or contain symlink components"
        )
    if not path.exists():
        return None
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        return _invalid_manifest(path, f"cannot read YAML: {type(exc).__name__}")
    data = {} if loaded is None else loaded
    if type(data) is not dict:
        return _invalid_manifest(path, "top-level document must be a table")
    return data


def _load_fleet_package_names(
    workspace_yml_path: str | Path,
) -> set[str] | InvalidDependencyMetadata:
    path = Path(workspace_yml_path)
    data = _load_manifest_table(path)
    if data is None:
        return set()
    if isinstance(data, InvalidDependencyMetadata):
        return data

    names: set[str] = set()
    walked = _walk_manifest_repo_names(
        data,
        names,
        manifest=path,
        skip_keys=NON_PACKAGE_SUBDIRECTORY_KEYS,
    )
    if walked is not None:
        return walked
    return names


def fleet_package_names(workspace_yml_path: str | Path) -> set[str]:
    """Every package name this fleet's canonical manifest declares.

    Only the URL's trailing path segment is used (never the ``${ENV_VAR}``
    host/path prefix), so this works unmodified inside a pre-push git hook's
    minimal environment, which need not have ``ARBORA_REPO_ORIGIN`` or
    similar set.
    Skips :data:`NON_PACKAGE_SUBDIRECTORY_KEYS` (``images``/``services``) when
    walking ``subdirectories`` so an infra/deploy repo never collides with an
    unrelated third-party PyPI package of the same name.
    """
    loaded = _load_fleet_package_names(workspace_yml_path)
    if isinstance(loaded, InvalidDependencyMetadata):
        logger.warning("Ignoring malformed fleet manifest: %s", loaded.detail)
        return set()
    return loaded


@dataclass
class DeclaredConstraint:
    """One dependency requirement declared by a repo, before it is checked."""

    package: str  # canonicalized
    raw_requirement: str
    specifier: str
    extras: tuple[str, ...]
    declared_by: str  # path to the pyproject.toml that declared it


def _resolve_fleet_packages(
    repo: Path, fleet_packages: set[str] | None, workspace_yml_path: str | Path | None
) -> set[str] | InvalidDependencyMetadata:
    if fleet_packages is not None:
        return fleet_packages
    manifest = (
        Path(workspace_yml_path)
        if workspace_yml_path is not None
        else _find_workspace_manifest(repo)
    )
    return _load_fleet_package_names(manifest) if manifest else set()


def _dependency_path_present(path: Path) -> bool:
    """Treat broken symlink components as present so they become blockers."""
    return path.exists() or _path_has_symlink_component(path)


def _ensure_regular_dependency_path(path: Path) -> None:
    """Reject symlink components and non-regular dependency metadata files."""
    current = path
    while True:
        if current.is_symlink():
            raise OSError(
                "dependency metadata must not be a symlink "
                "(path contains a symlink component)"
            )
        if current.parent == current:
            break
        current = current.parent
    if not path.is_file():
        raise OSError("dependency metadata must be a regular file")


def _load_pyproject_toml(
    pyproject_path: Path,
) -> dict[str, Any] | InvalidDependencyMetadata:
    try:
        _ensure_regular_dependency_path(pyproject_path)
        raw = pyproject_path.read_bytes()
        data = tomllib.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        return InvalidDependencyMetadata(
            declared_by=str(pyproject_path),
            detail=f"dependency metadata is unreadable: {exc}",
        )
    return data


def _validated_dependency_project(
    data: dict[str, Any], pyproject_path: Path
) -> tuple[str, list[str]] | InvalidDependencyMetadata:
    """Validate every project/dependency container before iteration."""
    project = _dependency_project_table(data, pyproject_path)
    if isinstance(project, InvalidDependencyMetadata):
        return project
    required = _dependency_required_fields(project, pyproject_path)
    if isinstance(required, InvalidDependencyMetadata):
        return required
    name, dependencies = required
    optional = _dependency_optional_groups(project, pyproject_path)
    if isinstance(optional, InvalidDependencyMetadata):
        return optional
    requirements = [
        *dependencies,
        *(item for items in optional.values() for item in items),
    ]
    return canonicalize_name(name), requirements


def _dependency_project_table(
    data: dict[str, Any], pyproject_path: Path
) -> dict[str, Any] | InvalidDependencyMetadata:
    project = data.get("project")
    if type(project) is not dict:
        return _invalid_dependency_metadata(pyproject_path, "[project] must be a table")
    return project


def _dependency_required_fields(
    project: dict[str, Any], pyproject_path: Path
) -> tuple[str, list[str]] | InvalidDependencyMetadata:
    name = project.get("name")
    dependencies = project.get("dependencies", [])
    if type(name) is not str or not name.strip():
        return _invalid_dependency_metadata(
            pyproject_path, "project.name must be a string"
        )
    if type(dependencies) is not list or not all(
        type(item) is str for item in dependencies
    ):
        return _invalid_dependency_metadata(
            pyproject_path, "project.dependencies must be a string list"
        )
    return name, dependencies


def _dependency_optional_groups(
    project: dict[str, Any], pyproject_path: Path
) -> dict[str, list[str]] | InvalidDependencyMetadata:
    optional = project.get("optional-dependencies", {})
    if type(optional) is not dict or not all(type(group) is str for group in optional):
        return _invalid_dependency_metadata(
            pyproject_path, "project.optional-dependencies must be a table"
        )
    if not all(
        type(items) is list and all(type(item) is str for item in items)
        for items in optional.values()
    ):
        return _invalid_dependency_metadata(
            pyproject_path, "optional dependency groups must be string lists"
        )
    return optional


def _invalid_dependency_metadata(
    pyproject_path: Path, detail: str
) -> InvalidDependencyMetadata:
    return InvalidDependencyMetadata(declared_by=str(pyproject_path), detail=detail)


def _read_dependency_requirements(
    pyproject_path: Path,
) -> tuple[str, list[str]] | InvalidDependencyMetadata:
    data = _load_pyproject_toml(pyproject_path)
    if isinstance(data, InvalidDependencyMetadata):
        return data
    return _validated_dependency_project(data, pyproject_path)


def _constraint_from_requirement(
    raw: str,
    fleet_packages: set[str],
    own_name: str,
    pyproject_path: Path,
    seen: set[tuple[str, str]],
) -> DeclaredConstraint | InvalidDependencyMetadata | None:
    try:
        req = Requirement(raw)
    except InvalidRequirement:
        return _invalid_dependency_metadata(
            pyproject_path, f"invalid dependency requirement: {raw!r}"
        )
    name = canonicalize_name(req.name)
    if name not in fleet_packages or name == own_name:
        return None  # not a fleet package, or a repo gating on its own name
    specifier = str(req.specifier)
    # The same requirement (e.g. "scion-sdk>=2.0.0,<3.0.0")
    # routinely repeats verbatim across `dependencies` and several
    # `optional-dependencies` groups -- dedupe on (package, specifier) so
    # one real gap is reported once, not once per group it happens to
    # appear in.
    dedup_key = (name, specifier)
    if dedup_key in seen:
        return None
    seen.add(dedup_key)
    return DeclaredConstraint(
        package=name,
        raw_requirement=raw,
        specifier=specifier,
        extras=tuple(sorted(req.extras)),
        declared_by=str(pyproject_path),
    )


def _declared_fleet_constraints(
    repo_path: str | Path,
    *,
    fleet_packages: set[str] | None,
    workspace_yml_path: str | Path | None,
) -> list[DeclaredConstraint | InvalidDependencyMetadata]:
    """Resolve scope, validate metadata, and collect its constraints."""
    repo = Path(repo_path)
    resolved_scope = _resolve_fleet_packages(repo, fleet_packages, workspace_yml_path)
    if isinstance(resolved_scope, InvalidDependencyMetadata):
        return [resolved_scope]
    fleet_packages = resolved_scope

    pyproject_path = repo / _PYPROJECT_NAME
    if not _dependency_path_present(pyproject_path):
        return []

    validated = _read_dependency_requirements(pyproject_path)
    if isinstance(validated, InvalidDependencyMetadata):
        return [validated]
    if not fleet_packages:
        return []
    own_name, requirements = validated
    out: list[DeclaredConstraint | InvalidDependencyMetadata] = []
    seen: set[tuple[str, str]] = set()
    for raw in requirements:
        constraint = _constraint_from_requirement(
            raw, fleet_packages, own_name, pyproject_path, seen
        )
        if constraint is not None:
            out.append(constraint)
    return out


def declared_fleet_constraints(
    repo_path: str | Path,
    *,
    fleet_packages: set[str] | None = None,
    workspace_yml_path: str | Path | None = None,
) -> list[DeclaredConstraint | InvalidDependencyMetadata]:
    """This repo's own declared dependency constraints on OTHER fleet packages.

    ``fleet_packages`` scopes the check to intra-fleet names — never every
    third-party pin, which is out of scope for a *fleet* readiness gate and
    would make the gate noisy on ordinary PyPI releases this fleet doesn't
    control. Pass it explicitly, or a ``workspace_yml_path`` to derive it via
    :func:`fleet_package_names`; with neither, ``workspace.yml`` is looked up
    at the repo root and each of its parents (the layout every fleet repo and
    the top-level workspace share), and an empty declared-constraint list
    (never an error) results when no manifest is found — a repo with no
    reachable manifest has no known fleet scope to check, not a failure.
    """
    return _declared_fleet_constraints(
        repo_path,
        fleet_packages=fleet_packages,
        workspace_yml_path=workspace_yml_path,
    )


def hook_declared(repo_path: str | Path) -> bool:
    """Does ``repo_path``'s own ``.pre-commit-config.yaml`` declare the
    :data:`HOOK_ID` hook?

    A simple substring probe — the same idempotency check
    ``scripts/sweep_dependency_readiness_hook.py`` already uses to decide
    whether a repo needs the hook injected, reused here rather than a second
    YAML-parsing implementation. Fleet rollout of the hook is gradual (that
    script's own docstring), so a caller must be able to tell "this repo
    declares a fleet constraint but can't be gate-verified yet" apart from
    "this repo's gate genuinely failed" — this is that check.
    """
    config_path = Path(repo_path) / ".pre-commit-config.yaml"
    if not config_path.exists():
        return False
    try:
        content = config_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return f"id: {HOOK_ID}" in content


def _find_workspace_manifest(
    start: Path, filename: str = "workspace.yml"
) -> Path | None:
    """Walk upward from ``start`` for ``workspace.yml`` — the same manifest
    named canonical in ``AGENTS.md``/``workspace.yml`` at the workspace root,
    and mirrored into ``repository_manager/workspace.yml``. Checks the repo's
    own package data copy first (always present, travels with the install),
    then each ancestor directory.
    """
    packaged = Path(__file__).parent / filename
    if packaged.exists():
        # A cache-symlink install (``uv pip install --link-mode=symlink``)
        # places the packaged files as symlinks into the local package
        # cache; resolve to the installed real path so the seed is readable
        # by ``_load_manifest_table``, which refuses symlink components on
        # user-supplied manifest paths.
        return packaged.resolve()
    current = start.resolve()
    for _ in range(8):
        candidate = current / filename
        if candidate.exists():
            return candidate
        if current.parent == current:
            break
        current = current.parent
    return None


# --------------------------------------------------------------------------- #
# The satisfiability check — one constraint against one or more indexes.
# --------------------------------------------------------------------------- #

CheckStatus = Literal[
    "satisfied",
    "unsatisfied",
    "source_only",
    "no_compatible_wheel",
    "partial_publish",
    "index_unreachable",
    "package_unknown",
    "invalid_metadata",
]

#: The advisory a satisfied check carries when its matching version has a
#: compatible wheel but no sdist. Never a failure (pipelines PIPE-RELEASE-R008).
SDIST_MISSING = "sdist_missing"

#: ``(package, version) -> RunState`` of the release run that publishes that
#: version, as the forge reports it (:mod:`repository_manager.forge_status`).
ReleaseRunProbe = Callable[[str, str], str]

_RUN_IN_PROGRESS = frozenset({"queued", "in_progress"})


@dataclass
class ConstraintCheck:
    """The verdict for one declared constraint against the configured index/es.

    ``"satisfied"`` means a matching version has a wheel compatible with the
    target, or the consumer allows a source build and the version has an
    sdist. A satisfied check may carry the advisory ``"sdist_missing"`` in
    ``advisories``; that never fails the gate.

    A matching version without a compatible wheel fails as ``"source_only"``
    (an sdist only) or ``"no_compatible_wheel"``. It reports as
    ``"partial_publish"`` instead only while the forge reports that version's
    release run as still in progress. That is a transient state: retry, do
    not treat it as unsatisfiable. Once the run has concluded, or when the
    forge cannot say, the version is judged by the wheel rule above.

    ``yanked_but_would_match`` lists any version that WOULD have satisfied
    the specifier but was excluded because every one of its files is yanked
    (PEP 592).
    """

    package: str
    raw_requirement: str
    specifier: str
    declared_by: str
    status: CheckStatus
    index_urls_checked: list[str] = field(default_factory=list)
    matching_version: str | None = None
    latest_available: str | None = None
    partial_publish_version: str | None = None
    unavailable_version: str | None = None
    advisories: list[str] = field(default_factory=list)
    yanked_but_would_match: list[str] = field(default_factory=list)
    detail: str = ""

    @property
    def satisfied(self) -> bool:
        return self.status == "satisfied"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _ConstraintCheckState:
    """Accumulated state across the index scan in :func:`check_constraint`."""

    checked: list[str] = field(default_factory=list)
    best_latest: str | None = None
    saw_reachable_index: bool = False
    unreachable_errors: list[str] = field(default_factory=list)
    # (version, index_url, status) of the best matching version without a wheel.
    best_unavailable: tuple[str, str, CheckStatus] | None = None
    yanked_but_would_match: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _IndexFetchOptions:
    timeout: float
    retries: int
    retry_delay_s: float


@dataclass(frozen=True)
class _WheelRule:
    """The consumer side of the rule: its source-build allow-list and probe."""

    allow_source_build: frozenset[str] = frozenset()
    release_run_state: ReleaseRunProbe | None = None

    @classmethod
    def build(cls, names: Collection[str], probe: ReleaseRunProbe | None) -> _WheelRule:
        return cls(frozenset(map(canonicalize_name, names)), probe)

    def allows_source(self, package: str) -> bool:
        return canonicalize_name(package) in self.allow_source_build


def _fetch_available_versions(
    backend: IndexBackend,
    constraint: DeclaredConstraint,
    index_url: str,
    options: _IndexFetchOptions,
) -> tuple[AvailableVersions | None, Exception | None]:
    """One index, with the publish-propagation retry.

    Returns ``(available, last_error)``. ``last_error`` is set only when
    every attempt hit an unreachable index; ``available`` is ``None`` with no
    error when the index was reached but does not know this package.
    """
    last_error: Exception | None = None
    for attempt in range(options.retries):
        try:
            return (
                backend.available_versions(
                    constraint.package, index_url=index_url, timeout=options.timeout
                ),
                None,
            )
        except PackageUnknownError:
            return None, None  # reached the index; it just doesn't know this package
        except IndexUnreachableError as exc:
            last_error = exc
            if attempt + 1 < options.retries:
                time.sleep(options.retry_delay_s)
    return None, last_error


def _best_match(versions: Iterable[str], specifier: SpecifierSet) -> str | None:
    matches = [Version(v) for v in versions if specifier.contains(v, prereleases=False)]
    return str(max(matches)) if matches else None


def _best_available(
    package: str,
    available: AvailableVersions,
    specifier: SpecifierSet,
    rule: _WheelRule,
) -> tuple[str | None, str | None]:
    """``(best match, best wheel match)``; an allowed sdist-only version counts."""
    best_wheel = _best_match(available.versions, specifier)
    pool = list(available.versions)
    if rule.allows_source(package):
        pool.extend(available.source_only_versions)
    return _best_match(pool, specifier), best_wheel


def _satisfied_note(
    best_match: str, best_wheel: str | None, available: AvailableVersions
) -> tuple[list[str], str]:
    if best_match != best_wheel:
        return [], " as an sdist (allow-source-build)"
    if best_match in available.sdist_missing_versions:
        return [SDIST_MISSING], (
            f" (advisory {SDIST_MISSING}: the release has a wheel but no sdist)"
        )
    return [], ""


def _record_satisfied_match(
    constraint: DeclaredConstraint,
    index_url: str,
    state: _ConstraintCheckState,
    available: AvailableVersions,
    specifier: SpecifierSet,
    rule: _WheelRule,
) -> ConstraintCheck | None:
    best_match, best_wheel = _best_available(
        constraint.package, available, specifier, rule
    )
    if best_match is None:
        return None
    advisories, note = _satisfied_note(best_match, best_wheel, available)
    return ConstraintCheck(
        package=constraint.package,
        raw_requirement=constraint.raw_requirement,
        specifier=constraint.specifier,
        declared_by=constraint.declared_by,
        status="satisfied",
        index_urls_checked=state.checked,
        matching_version=best_match,
        latest_available=available.latest,
        advisories=advisories,
        detail=(
            f"{constraint.package} {constraint.specifier or '(any)'}: "
            f"{best_match} satisfies it, available from {index_url}{note}"
        ),
    )


def _accumulate_unavailable_and_yanked(
    state: _ConstraintCheckState,
    available: AvailableVersions,
    specifier: SpecifierSet,
    index_url: str,
) -> None:
    for versions, status in (
        (available.source_only_versions, "source_only"),
        (available.incompatible_versions, "no_compatible_wheel"),
    ):
        match = _best_match(versions, specifier)
        if match is None:
            continue
        best = state.best_unavailable
        if best is None or Version(match) > Version(best[0]):
            state.best_unavailable = (match, index_url, cast(CheckStatus, status))

    yanked_matches = [
        v
        for v in available.yanked_versions
        if specifier.contains(v, prereleases=False)
        and v not in state.yanked_but_would_match
    ]
    state.yanked_but_would_match.extend(yanked_matches)


def _check_index_for_constraint(
    constraint: DeclaredConstraint,
    index_url: str,
    backend: IndexBackend,
    options: _IndexFetchOptions,
    specifier: SpecifierSet,
    state: _ConstraintCheckState,
    rule: _WheelRule,
) -> ConstraintCheck | None:
    """Check one index; updates ``state`` in place.

    Returns a SATISFIED :class:`ConstraintCheck` to short-circuit the caller,
    or ``None`` to keep scanning the remaining indexes.
    """
    state.checked.append(index_url)
    available, last_error = _fetch_available_versions(
        backend, constraint, index_url, options
    )
    if available is None and last_error is not None:
        state.unreachable_errors.append(f"{index_url}: {last_error}")
        return None  # this index never answered; try the next configured one

    state.saw_reachable_index = True
    if available is None:
        return None  # reached, package unknown to this index; try the next

    if available.latest and (
        state.best_latest is None
        or Version(available.latest) > Version(state.best_latest)
    ):
        state.best_latest = available.latest

    satisfied = _record_satisfied_match(
        constraint, index_url, state, available, specifier, rule
    )
    if satisfied is not None:
        return satisfied

    _accumulate_unavailable_and_yanked(state, available, specifier, index_url)
    return None


def _index_unreachable_result(
    constraint: DeclaredConstraint, state: _ConstraintCheckState
) -> ConstraintCheck:
    return ConstraintCheck(
        package=constraint.package,
        raw_requirement=constraint.raw_requirement,
        specifier=constraint.specifier,
        declared_by=constraint.declared_by,
        status="index_unreachable",
        index_urls_checked=state.checked,
        detail=(
            f"could not reach any configured index to check {constraint.package} "
            f"{constraint.specifier}: " + "; ".join(state.unreachable_errors)
        ),
    )


def _release_run_state(rule: _WheelRule, package: str, version: str) -> str:
    """The forge's run state for the release of ``version``, or ``unknown``."""
    if rule.release_run_state is None:
        return "unknown"
    try:
        return str(rule.release_run_state(package, version))
    except Exception as exc:  # a probe failure degrades, never blocks
        logger.warning("release-run probe failed for %s %s: %s", package, version, exc)
        return "unknown"


def _unavailable_result(
    constraint: DeclaredConstraint, state: _ConstraintCheckState, rule: _WheelRule
) -> ConstraintCheck:
    assert state.best_unavailable is not None
    version, index_url, status = state.best_unavailable
    run_state = _release_run_state(rule, constraint.package, version)
    in_progress = run_state in _RUN_IN_PROGRESS
    what = (
        "has only an sdist"
        if status == "source_only"
        else "has no wheel compatible with the target interpreter or platform"
    )
    if in_progress:
        detail = (
            f"{constraint.package} {constraint.specifier or '(any)'}: "
            f"{version} would satisfy it but {what} on {index_url} yet, and its "
            f"release run is still {run_state}; this is a publish in flight, "
            "retry rather than treating it as a hard failure."
        )
    else:
        fix = (
            f"; publish a compatible wheel, or add {constraint.package!r} to "
            "[tool.pipelines] allow-source-build"
            if status == "source_only"
            else "; publish a wheel for the target"
        )
        detail = (
            f"{constraint.package} {constraint.specifier or '(any)'} (from "
            f"{constraint.declared_by}): {version} {what} on {index_url}{fix}."
        )
    return ConstraintCheck(
        package=constraint.package,
        raw_requirement=constraint.raw_requirement,
        specifier=constraint.specifier,
        declared_by=constraint.declared_by,
        status="partial_publish" if in_progress else status,
        index_urls_checked=state.checked,
        latest_available=state.best_latest,
        partial_publish_version=version if in_progress else None,
        unavailable_version=version,
        yanked_but_would_match=sorted(state.yanked_but_would_match, key=Version),
        detail=detail,
    )


def _unsatisfied_result(
    constraint: DeclaredConstraint, state: _ConstraintCheckState
) -> ConstraintCheck:
    yanked_note = (
        f" (note: {', '.join(sorted(state.yanked_but_would_match, key=Version))} would "
        "satisfy this constraint but every file for that release has been "
        "yanked)"
        if state.yanked_but_would_match
        else ""
    )
    return ConstraintCheck(
        package=constraint.package,
        raw_requirement=constraint.raw_requirement,
        specifier=constraint.specifier,
        declared_by=constraint.declared_by,
        status="unsatisfied",
        index_urls_checked=state.checked,
        latest_available=state.best_latest,
        yanked_but_would_match=sorted(state.yanked_but_would_match, key=Version),
        detail=(
            f"{constraint.package} declares {constraint.specifier or '(any)'} "
            f"(from {constraint.declared_by}) but the configured index "
            f"({', '.join(state.checked)}) currently offers at most "
            f"{state.best_latest or 'no published version'} — unsatisfiable right now."
            f"{yanked_note}"
        ),
    )


def check_constraint(
    constraint: DeclaredConstraint | InvalidDependencyMetadata,
    *,
    index_urls: Sequence[str],
    backend: IndexBackend | None = None,
    timeout: float = 10.0,
    retries: int = 2,
    retry_delay_s: float = 3.0,
    allow_source_build: Collection[str] = (),
    release_run_state: ReleaseRunProbe | None = None,
) -> ConstraintCheck:
    """Is ``constraint`` satisfiable from any of ``index_urls`` right now?

    Tries each index in order (matching resolver precedence: the first index
    with the package wins). A brief retry (``retries`` attempts,
    ``retry_delay_s`` apart) absorbs the publish-but-not-yet-CDN-visible
    window.

    A version is available when it has a wheel compatible with the target
    (see :class:`AvailableVersions`). ``allow_source_build`` names the
    packages for which an sdist-only version also counts.
    ``release_run_state`` reports the forge's run state for a version's
    release; only a ``queued``/``in_progress`` run turns an unavailable
    match into ``"partial_publish"``.

    Fails closed: if every configured index is unreachable, the verdict is
    ``"index_unreachable"`` (never silently treated as satisfied). If at least
    one index was reached but none had a satisfying version, the verdict is
    ``"unsatisfied"`` and ``latest_available`` names what IS published.
    """
    if isinstance(constraint, InvalidDependencyMetadata):
        return ConstraintCheck(
            package="<invalid-metadata>",
            raw_requirement="",
            specifier="",
            declared_by=constraint.declared_by,
            status="invalid_metadata",
            detail=constraint.detail,
        )
    rule = _WheelRule.build(allow_source_build, release_run_state)
    return _check_declared_constraint(
        constraint,
        index_urls=index_urls,
        backend=backend,
        options=_IndexFetchOptions(
            timeout=timeout, retries=retries, retry_delay_s=retry_delay_s
        ),
        rule=rule,
    )


def _check_declared_constraint(
    constraint: DeclaredConstraint,
    *,
    index_urls: Sequence[str],
    backend: IndexBackend | None,
    options: _IndexFetchOptions,
    rule: _WheelRule,
) -> ConstraintCheck:
    backend = backend or PyPISimpleIndexBackend()
    specifier = (
        SpecifierSet(constraint.specifier) if constraint.specifier else SpecifierSet()
    )
    return _scan_constraint_indexes(
        constraint, index_urls, backend, options, specifier, rule
    )


def _scan_constraint_indexes(
    constraint: DeclaredConstraint,
    index_urls: Sequence[str],
    backend: IndexBackend,
    options: _IndexFetchOptions,
    specifier: SpecifierSet,
    rule: _WheelRule,
) -> ConstraintCheck:
    state = _ConstraintCheckState()
    for index_url in index_urls:
        result = _check_index_for_constraint(
            constraint, index_url, backend, options, specifier, state, rule
        )
        if result is not None:
            return result
    return _constraint_failure_result(constraint, state, rule)


def _constraint_failure_result(
    constraint: DeclaredConstraint, state: _ConstraintCheckState, rule: _WheelRule
) -> ConstraintCheck:
    if not state.saw_reachable_index:
        return _index_unreachable_result(constraint, state)
    if state.best_unavailable is not None:
        return _unavailable_result(constraint, state, rule)
    return _unsatisfied_result(constraint, state)


# --------------------------------------------------------------------------- #
# The override — one explicit, loud, auditable escape hatch.
# --------------------------------------------------------------------------- #


def _record_override(
    *, reason: str, repo_path: str | Path, failures: Sequence[Any]
) -> Path:
    """Append one audit line to ``<repo>/.git/dependency-readiness-overrides.log``.

    ``.git`` is always present, always writable, never tracked, and local to
    the checkout that was overridden — no shared-resource contention with
    another lane/session (CONCEPT:RM-DEP-READY loud-override).
    """
    git_dir = Path(repo_path) / ".git"
    log_path = (
        git_dir / "dependency-readiness-overrides.log"
        if git_dir.is_dir()
        else Path(repo_path) / ".dependency-readiness-overrides.log"
    )
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "reason": reason,
        "repo_path": str(repo_path),
        "user": os.environ.get("USER") or os.environ.get("USERNAME") or "unknown",
        "failures": [f.as_dict() for f in failures],
    }
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return log_path


def _print_override_banner(
    *, reason: str, failures: Sequence[Any], log_path: Path, stream=None
) -> None:
    # `stream` is resolved HERE, not as a default-argument value bound once at
    # import time -- a bound-at-def-time `sys.stderr` would keep pointing at
    # the original stream after pytest's `capsys` (or anything else) swaps
    # `sys.stderr` at call time, silently going unseen.
    if stream is None:
        stream = sys.stderr
    print("=" * 78, file=stream)
    print(
        "DEPENDENCY-READINESS GATE OVERRIDDEN — this push is NOT verified", file=stream
    )
    print(f"  reason ({OVERRIDE_ENV_VAR}): {reason}", file=stream)
    print(f"  audit record: {log_path}", file=stream)
    for f in failures:
        print(f"  BYPASSED: {f.detail}", file=stream)
    print("=" * 78, file=stream)


# --------------------------------------------------------------------------- #
# Layer 1 — the pre-push hook entrypoint.
# --------------------------------------------------------------------------- #


@dataclass
class ReadinessReport:
    ok: bool
    repo_path: str
    checks: list[ConstraintCheck] = field(default_factory=list)
    overridden: bool = False
    override_reason: str | None = None
    override_log: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "repo_path": self.repo_path,
            "checks": [c.as_dict() for c in self.checks],
            "overridden": self.overridden,
            "override_reason": self.override_reason,
            "override_log": self.override_log,
        }


def allow_source_build(repo_path: str | Path) -> frozenset[str]:
    """The consumer's ``[tool.pipelines] allow-source-build`` names, canonical.

    Mirrors the pipelines publish guard: each entry is an exact distribution
    name; a wildcard such as ``:all:`` is ignored with a warning, never
    widened to every package.
    """
    pyproject = Path(repo_path) / _PYPROJECT_NAME
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return frozenset()
    raw = data.get("tool", {}).get("pipelines", {}).get("allow-source-build", [])
    if not isinstance(raw, list):
        logger.warning("%s: allow-source-build must be a list; ignored", pyproject)
        return frozenset()
    names: set[str] = set()
    for entry in raw:
        if not isinstance(entry, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", entry):
            logger.warning("%s: allow-source-build entry %r ignored", pyproject, entry)
            continue
        names.add(canonicalize_name(entry))
    return frozenset(names)


#: Resolved once, like every other module in this package that shells out to
#: git (``build_queue._TRUSTED_GIT``, ``destructive_guard._TRUSTED_GIT``, ...):
#: avoids a bandit B607 partial-executable-path finding.
_TRUSTED_GIT = shutil.which("git") or "git"

#: Env vars a git hook invocation sets that git honors OVER an explicit
#: ``-C <path>`` -- this repository's own pre-push hook runs this module AS a
#: child of a real ``git push``, which exports ``GIT_DIR``/``GIT_INDEX_FILE``/
#: etc. into the hook's process. A bare ``subprocess.run(["git", "-C",
#: checkout, ...])`` inherits them silently and resolves against the WRONG
#: repository regardless of ``-C`` (confirmed: ``GIT_DIR=real/.git git -C tmp
#: config core.bare true`` mutates ``real``, not ``tmp``). Same defect class as
#: ``scion-sdk/scripts/_git_subprocess_env.py``'s
#: ``strip_inherited_git_repository_env``/``sanitized_git_env`` and this
#: repo's own ``tests/conftest.py`` ``isolated_git_subprocess_env`` -- a
#: parallel copy, not an import, because both of those live outside this
#: package (one in a sibling repo, one in test-only code this module must not
#: depend on to stay importable in a real hook).
_GIT_REPOSITORY_POINTER_ENV_NAMES = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_CEILING_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_NAMESPACE",
)
_GIT_REPOSITORY_POINTER_ENV_PREFIXES = ("GIT_AUTHOR_", "GIT_COMMITTER_", "GIT_CONFIG")


def _sanitized_git_subprocess_env() -> dict[str, str]:
    """A copy of the process environment with git-repository-redirecting
    vars stripped, for every ``git`` subprocess this module starts."""
    return {
        key: value
        for key, value in os.environ.items()
        if key not in _GIT_REPOSITORY_POINTER_ENV_NAMES
        and not key.startswith(_GIT_REPOSITORY_POINTER_ENV_PREFIXES)
    }


def _run_git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str] | None:
    """Run one sanitized, bounded git command; ``None`` on any failure to
    start it (not a git repository, git missing, timeout, ...) -- callers
    treat that as "could not resolve", never as a false positive/negative."""
    try:
        return subprocess.run(  # fixed argv, absolute git path
            [_TRUSTED_GIT, "-C", str(cwd), *args],
            capture_output=True,
            text=True,
            env=_sanitized_git_subprocess_env(),
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _git_toplevel(start: Path) -> Path | None:
    """The real working-tree root of ``start`` -- the canonical checkout's own
    directory, or a linked worktree's own directory (never the main
    worktree's), matching how a pre-push hook actually runs: from wherever
    ``git push`` was invoked."""
    result = _run_git(["rev-parse", "--show-toplevel"], start)
    if result is None or result.returncode != 0:
        return None
    output = result.stdout.strip()
    return Path(output).resolve() if output else None


def _git_remote_names(checkout: Path) -> list[str]:
    result = _run_git(["remote"], checkout)
    if result is None or result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _git_remote_url(checkout: Path, remote: str) -> str | None:
    result = _run_git(["remote", "get-url", remote], checkout)
    if result is None or result.returncode != 0:
        return None
    output = result.stdout.strip()
    return output or None


def _git_remote_urls_preferring_origin(checkout: Path) -> list[str]:
    """Every remote URL configured on ``checkout``, ``origin`` first (the
    conventional single-remote case) -- a linked worktree shares its main
    worktree's remotes, which is exactly why matching on the remote resolves
    a worktree to its canonical repository identity."""
    names = _git_remote_names(checkout)
    ordered = (
        ["origin", *(name for name in names if name != "origin")]
        if "origin" in names
        else names
    )
    urls = []
    for name in ordered:
        url = _git_remote_url(checkout, name)
        if url:
            urls.append(url)
    return urls


_SCP_LIKE_GIT_URL = re.compile(r"^[\w.-]*@[^/:]+:(?P<path>.+)$")


def forge_release_run_probe(repo_path: str | Path) -> ReleaseRunProbe | None:
    """A probe asking the consumer's own forge for a dependency's release run.

    Fleet packages publish from a repository of the same name under the same
    owner as the consumer, tagged ``v<version>``. The probe is consulted only
    when a matching version has no compatible wheel. Any failure, including no
    forge client, reads as ``"unknown"`` and the wheel rule decides.
    """
    checkout = _git_toplevel(Path(repo_path).resolve())
    remotes = _git_remote_urls_preferring_origin(checkout) if checkout else []
    for remote in remotes:
        owner_repo = forge_status.owner_repo_from_remote(remote)
        if owner_repo is not None:
            return _forge_probe(forge_status.backend_for_remote(remote), owner_repo[0])
    return None


def _forge_probe(backend: forge_status.ForgeBackend, owner: str) -> ReleaseRunProbe:
    def probe(package: str, version: str) -> str:
        return backend.latest_run_for_ref(
            owner, canonicalize_name(package), f"v{version}"
        ).state

    return probe


def _check_tree_constraints(
    repo: Path,
    backend: IndexBackend | None,
    timeout: float,
    release_run_state: ReleaseRunProbe | None,
    fleet_packages: set[str] | None,
) -> list[ConstraintCheck]:
    index_urls = resolve_index_urls(repo)
    allowed = allow_source_build(repo)
    probe = release_run_state or forge_release_run_probe(repo)
    return [
        check_constraint(
            c,
            index_urls=index_urls,
            backend=backend,
            timeout=timeout,
            allow_source_build=allowed,
            release_run_state=probe,
        )
        for c in declared_fleet_constraints(repo, fleet_packages=fleet_packages)
    ]


def check_tree(
    path: str | Path | None = None,
    *,
    fleet_packages: set[str] | None = None,
    backend: IndexBackend | None = None,
    timeout: float = 10.0,
    release_run_state: ReleaseRunProbe | None = None,
) -> ReadinessReport:
    """Layer 1: is every intra-fleet constraint THIS repo declares satisfiable?

    Mirrors :func:`repository_manager.parse_gate.check_tree`'s shape (a report
    dataclass, mutates nothing) so it slots into the same pre-commit-hook
    convention. Reads the repo's ``[tool.pipelines] allow-source-build`` and,
    unless ``release_run_state`` is given, asks the repo's forge for in-progress
    release runs (:func:`forge_release_run_probe`). Honors :data:`OVERRIDE_ENV_VAR` — never a silent skip: an
    override still runs every check, still reports every failure, and prints +
    audit-logs the bypass loudly before returning ``ok=True``.
    """
    repo = Path(path or Path.cwd())
    checks = _check_tree_constraints(
        repo, backend, timeout, release_run_state, fleet_packages
    )
    failures = [c for c in checks if not c.satisfied]
    ok = not failures

    override_reason = os.environ.get(OVERRIDE_ENV_VAR, "").strip()
    overridden = False
    override_log: str | None = None
    if failures and override_reason:
        log_path = _record_override(
            reason=override_reason, repo_path=repo, failures=failures
        )
        _print_override_banner(
            reason=override_reason, failures=failures, log_path=log_path
        )
        overridden = True
        override_log = str(log_path)
        ok = True

    return ReadinessReport(
        ok=ok,
        repo_path=str(repo),
        checks=checks,
        overridden=overridden,
        override_reason=override_reason or None,
        override_log=override_log,
    )


# --------------------------------------------------------------------------- #
# CLI — the pre-commit hook entrypoint.
# --------------------------------------------------------------------------- #


def _dispatch_check(kwargs: dict[str, Any]) -> dict[str, Any]:
    return check_tree(kwargs.get("path")).as_dict()


_DISPATCH_ACTIONS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "check": _dispatch_check,
}


def dispatch(action: str, **kwargs: Any) -> dict[str, Any]:
    """One action core, mirroring ``parse_gate.dispatch`` — the CLI and the
    ``rm_gates`` MCP tool dispatch into this instead of a second implementation.

    ``check``: this repo's readiness (``path``)."""
    handler = _DISPATCH_ACTIONS.get(action)
    if handler is None:
        return {"ok": False, "error": f"unknown action: {action}"}
    return handler(kwargs)


def _print_check(check: ConstraintCheck) -> None:
    mark = "OK" if check.satisfied else check.status.upper()
    print(f"  [{mark}] {check.detail}")
    for advisory in check.advisories:
        print(f"  [ADVISORY {advisory}] {check.package} {check.matching_version}")


def _print_human_report(report: Any) -> None:
    if not report.checks:
        print("dependency-readiness: no intra-fleet constraints declared here")
    for c in report.checks:
        _print_check(c)
    print(
        "OK"
        if report.ok and not report.overridden
        else ("OVERRIDDEN" if report.overridden else "FAILED")
    )


def main(argv: list[str] | None = None) -> int:
    """``python -m repository_manager.dependency_readiness [path]`` — the
    ``[manual]`` release hook entry. Exit 1 on any unsatisfiable
    intra-fleet constraint (0 if overridden — see :data:`OVERRIDE_ENV_VAR`)."""
    import argparse

    parser = argparse.ArgumentParser(prog="dependency-readiness", description=__doc__)
    parser.add_argument("path", nargs="?", default=".")
    parser.add_argument("--json", action="store_true", help="emit the raw report")
    args = parser.parse_args(argv)

    report = check_tree(args.path)
    if args.json:
        print(json.dumps(report.as_dict(), indent=2))
    else:
        _print_human_report(report)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
