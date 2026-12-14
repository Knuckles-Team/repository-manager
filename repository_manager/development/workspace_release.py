"""Pure C-11 workspace release records and dependency graph validation.

This module is deliberately a planning boundary, not a release executor.  It
contains immutable records for repository/package identity, versions, dependency
edges, and version floors, together with a deterministic in-memory graph builder.
It does not read a checkout, run a command, contact a network, or write a file.
The bounded metadata adapters live in :mod:`workspace_metadata`.

Repository identity is always the canonical workspace-relative identifier.  A
repository's final path component is a display label only; it is never used as
an identity or as an owner lookup key.  This matters for workspaces containing,
for example, both ``services/foo`` and ``agent-packages/foo``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator, Mapping, MutableSequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import PurePosixPath
from typing import TypeVar, cast

C11_CONTRACT_VERSION = 1

# These are model-level bounds.  File and parsed-document bounds belong to the
# metadata reader's ``MetadataLimits`` so callers can tune those independently.
MAX_PROJECTS = 2_048
MAX_PACKAGES = 8_192
MAX_EDGES = 32_768
MAX_PLAN_STAGES = 16_384
MAX_STRING_LENGTH = 4_096

_SHA = re.compile(r"^[0-9a-fA-F]{40,64}$")
_VERSION = re.compile(
    r"^(?P<major>0|[1-9][0-9]*)\."
    r"(?P<minor>0|[1-9][0-9]*)\."
    r"(?P<patch>0|[1-9][0-9]*)"
    r"(?:[-+](?P<suffix>[0-9A-Za-z][0-9A-Za-z.-]*))?$"
)
_PYTHON_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_RUST_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_NODE_NAME = re.compile(r"^(?:@[A-Za-z0-9._~-]+/)?[A-Za-z0-9._~-]+$")
_FLOOR = re.compile(r"^(?P<operator>\^|~=|~|>=|>|==)?\s*(?P<version>[^\s,|]+)$")
_T = TypeVar("_T")


class WorkspaceReleaseError(ValueError):
    """Base error for an invalid pure workspace release record or graph."""


class GraphDiagnosticCode(StrEnum):
    """Stable diagnostic codes emitted before a release plan can be applied."""

    DUPLICATE_PROJECT = "duplicate_project"
    DUPLICATE_PACKAGE = "duplicate_package"
    CONFLICTING_VERSION_SOURCE = "conflicting_version_source"
    MISSING_PROJECT = "missing_project"
    MISSING_PACKAGE = "missing_package"
    AMBIGUOUS_PACKAGE_OWNER = "ambiguous_package_owner"
    DUPLICATE_EDGE = "duplicate_edge"
    DUPLICATE_REWRITE = "duplicate_rewrite"
    CONFLICTING_FLOOR = "conflicting_floor"
    CONFLICTING_REWRITE = "conflicting_rewrite"
    CYCLE = "cycle"
    UNKNOWN_FIELD = "unknown_field"
    INVALID_METADATA = "invalid_metadata"


@dataclass(frozen=True, slots=True)
class Diagnostic:
    """One deterministic, privacy-safe planning diagnostic."""

    code: GraphDiagnosticCode
    subject: str
    message: str
    details: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.code, GraphDiagnosticCode):
            raise WorkspaceReleaseError("diagnostic code must be supported")
        _bounded_text(self.subject, "diagnostic subject", max_length=MAX_STRING_LENGTH)
        _bounded_text(self.message, "diagnostic message", max_length=MAX_STRING_LENGTH)
        details: list[tuple[str, str]] = []
        for item in _bounded_sequence(
            self.details, "diagnostic details", max_items=MAX_PLAN_STAGES
        ):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise WorkspaceReleaseError(
                    "diagnostic details must contain key/value pairs"
                )
            key, value = item
            if not isinstance(key, str) or not isinstance(value, str):
                raise WorkspaceReleaseError("diagnostic details must contain strings")
            details.append((key, value))
        object.__setattr__(
            self,
            "details",
            tuple(
                sorted(
                    (
                        (
                            _bounded_text(key, "diagnostic detail key", max_length=128),
                            _bounded_text(
                                value,
                                "diagnostic detail value",
                                max_length=MAX_STRING_LENGTH,
                            ),
                        )
                        for key, value in details
                    )
                )
            ),
        )

    def canonical_payload(self) -> dict[str, object]:
        """Return stable JSON-compatible data for reports and graph digests."""

        return {
            "code": self.code.value,
            "subject": self.subject,
            "message": self.message,
            "details": [[key, value] for key, value in self.details],
        }


class GraphValidationError(WorkspaceReleaseError):
    """A graph refused to build because one or more diagnostics were found."""

    def __init__(self, diagnostics: Iterable[Diagnostic]):
        ordered = tuple(
            sorted(
                diagnostics,
                key=lambda item: (
                    item.code.value,
                    item.subject,
                    item.message,
                    item.details,
                ),
            )
        )
        if not ordered:
            raise ValueError("GraphValidationError requires at least one diagnostic")
        self.diagnostics = ordered
        summary = "; ".join(
            f"{item.code.value}: {item.subject}: {item.message}"
            + (
                f" ({', '.join(value for _, value in item.details)})"
                if item.details
                else ""
            )
            for item in ordered
        )
        super().__init__(summary)


def _bounded_text(
    value: object, field_name: str, *, max_length: int = MAX_STRING_LENGTH
) -> str:
    if not isinstance(value, str):
        raise WorkspaceReleaseError(f"{field_name} must be a string")
    if not value or value.strip() != value:
        raise WorkspaceReleaseError(f"{field_name} must be non-blank and trimmed")
    if len(value) > max_length:
        raise WorkspaceReleaseError(f"{field_name} exceeds the bounded length")
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in value):
        raise WorkspaceReleaseError(f"{field_name} contains a control character")
    return value


def _bounded_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise WorkspaceReleaseError(f"{field_name} must be a boolean")
    return value


def _reject_unbounded_sequence_type(value: object, field_name: str) -> None:
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(
        value, Iterable
    ):
        raise WorkspaceReleaseError(f"{field_name} must be a sequence")
    if isinstance(value, MutableSequence) and type(value) not in (list, tuple):
        raise WorkspaceReleaseError(f"{field_name} must be a sequence")


def _safe_next(iterator: object, field_name: str) -> tuple[object, bool]:
    """Read one item with privacy-safe failures; returns ``(item, exhausted)``."""

    try:
        return next(cast("Iterator[object]", iterator)), False
    except StopIteration:
        return None, True
    except Exception:
        raise WorkspaceReleaseError(f"{field_name} items could not be read") from None


def _bounded_sequence(
    value: object, field_name: str, *, max_items: int
) -> tuple[object, ...]:
    """Copy one collection with bounded iteration and privacy-safe failures."""

    _reject_unbounded_sequence_type(value, field_name)
    try:
        iterator = iter(cast("Iterable[object]", value))
    except Exception:
        raise WorkspaceReleaseError(f"{field_name} items could not be read") from None

    result: list[object] = []
    for _ in range(max_items):
        item, exhausted = _safe_next(iterator, field_name)
        if exhausted:
            return tuple(result)
        result.append(item)

    _, exhausted = _safe_next(iterator, field_name)
    if exhausted:
        return tuple(result)
    raise WorkspaceReleaseError(f"{field_name} exceeds the bounded item count")


def _typed_sequence(
    value: object,
    field_name: str,
    item_type: type[_T],
    *,
    max_items: int,
) -> tuple[_T, ...]:
    values = _bounded_sequence(value, field_name, max_items=max_items)
    if any(not isinstance(item, item_type) for item in values):
        raise WorkspaceReleaseError(
            f"{field_name} entries must be {item_type.__name__} values"
        )
    return cast(tuple[_T, ...], values)


def _reject_url_like_identity(text: str) -> None:
    if not text or "://" in text or "\\" in text or ":" in text:
        raise WorkspaceReleaseError(
            "repository identity must be a workspace-relative path, not a URL"
        )


def _reject_traversal_parts(parts: Iterable[str]) -> None:
    if any(part in {"", ".", ".."} for part in parts):
        raise WorkspaceReleaseError(
            "repository identity must be a canonical workspace-relative path"
        )


def canonical_repository_id(value: str) -> str:
    """Return the canonical ``repo:<workspace-relative-path>`` identity.

    Callers may pass the wire form or the workspace-relative path.  Absolute
    paths, URL-looking values, backslashes, and traversal components are
    rejected so a basename cannot accidentally become an identity.
    """

    text = _bounded_text(value, "repository identity", max_length=MAX_STRING_LENGTH)
    if text.startswith("repo:"):
        text = text[5:]
    _reject_url_like_identity(text)
    _reject_traversal_parts(text.split("/"))
    path = PurePosixPath(text)
    if path.is_absolute():
        raise WorkspaceReleaseError(
            "repository identity must be a canonical workspace-relative path"
        )
    _reject_traversal_parts(path.parts)
    return f"repo:{path.as_posix()}"


class Ecosystem(StrEnum):
    """Metadata ecosystem supported by checkpoint 1."""

    PYTHON = "python"
    RUST = "rust"
    NODE = "node"


class EdgeConfidence(StrEnum):
    """How strongly a resolved edge owner was established."""

    EXPLICIT = "explicit"
    INFERRED = "inferred"


def _normalize_package_name(ecosystem: Ecosystem, value: str) -> str:
    text = _bounded_text(value, "package name", max_length=256)
    pattern = {
        Ecosystem.PYTHON: _PYTHON_NAME,
        Ecosystem.RUST: _RUST_NAME,
        Ecosystem.NODE: _NODE_NAME,
    }[ecosystem]
    if not pattern.fullmatch(text):
        raise WorkspaceReleaseError(
            f"invalid {ecosystem.value} package name: {value!r}"
        )
    if ecosystem == Ecosystem.PYTHON:
        return re.sub(r"[-_.]+", "-", text).lower()
    if ecosystem == Ecosystem.RUST:
        return text.replace("_", "-").lower()
    return text


@dataclass(frozen=True, order=True, slots=True)
class PackageKey:
    """Canonical package identity scoped by its owning repository."""

    repository_id: str
    ecosystem: Ecosystem
    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.ecosystem, Ecosystem):
            raise WorkspaceReleaseError("package ecosystem must be supported")
        object.__setattr__(
            self, "repository_id", canonical_repository_id(self.repository_id)
        )
        object.__setattr__(
            self, "name", _normalize_package_name(self.ecosystem, self.name)
        )

    @property
    def value(self) -> str:
        """Stable wire identity; the repository path is intentionally included."""

        return f"{self.repository_id}::{self.ecosystem.value}:{self.name}"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, order=True, slots=True)
class Version:
    """Strict three-component release version used by all three ecosystems."""

    value: str

    def __post_init__(self) -> None:
        value = _bounded_text(self.value, "version", max_length=128)
        match = _VERSION.fullmatch(value)
        if match is None:
            raise WorkspaceReleaseError(
                "version must use MAJOR.MINOR.PATCH with an optional suffix"
            )
        object.__setattr__(self, "value", value)

    @property
    def numeric(self) -> tuple[int, int, int]:
        """Return the numeric portion for deterministic floor comparisons."""

        match = _VERSION.fullmatch(self.value)
        assert match is not None
        major, minor, patch = (
            int(match.group(part)) for part in ("major", "minor", "patch")
        )
        return major, minor, patch

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, order=True, slots=True)
class VersionFloor:
    """A supported lower-bound/equality constraint for one dependency edge."""

    operator: str
    version: Version

    def __post_init__(self) -> None:
        if not isinstance(self.version, Version):
            raise WorkspaceReleaseError("floor version must be a Version")
        operator = _bounded_text(self.operator, "floor operator", max_length=2)
        if operator not in {"^", "~", "~=", ">=", ">", "=="}:
            raise WorkspaceReleaseError(
                f"unsupported dependency floor operator: {operator}"
            )
        object.__setattr__(self, "operator", operator)

    @property
    def value(self) -> str:
        return f"{self.operator}{self.version.value}"

    @classmethod
    def parse(cls, value: str) -> VersionFloor:
        """Parse one bounded floor; compound/disjunctive specs are refused."""

        text = _bounded_text(value, "dependency floor", max_length=256)
        match = _FLOOR.fullmatch(text)
        if match is None:
            raise WorkspaceReleaseError(
                f"unsupported dependency floor format: {value!r}"
            )
        operator = match.group("operator") or "=="
        return cls(operator=operator, version=Version(match.group("version")))


@dataclass(frozen=True, order=True, slots=True)
class VersionSource:
    """One declared version and its non-executable metadata location."""

    location: str
    version: Version

    def __post_init__(self) -> None:
        if not isinstance(self.version, Version):
            raise WorkspaceReleaseError("version source must contain a Version")
        object.__setattr__(
            self, "location", _bounded_text(self.location, "version source location")
        )


def resolve_version_sources(
    package: PackageKey, sources: Iterable[VersionSource]
) -> tuple[Version, tuple[VersionSource, ...]]:
    """Resolve matching version declarations or raise a conflict diagnostic."""

    if not isinstance(package, PackageKey):
        raise WorkspaceReleaseError("version source package must be a PackageKey")
    ordered = tuple(
        sorted(sources, key=lambda source: (source.location, source.version.value))
    )
    if not ordered:
        raise WorkspaceReleaseError(f"package {package} has no version source")
    versions = {source.version.value for source in ordered}
    if len(versions) > 1:
        details = tuple((source.location, source.version.value) for source in ordered)
        diagnostic = Diagnostic(
            code=GraphDiagnosticCode.CONFLICTING_VERSION_SOURCE,
            subject=package.value,
            message="version sources disagree",
            details=details,
        )
        raise GraphValidationError((diagnostic,))
    return ordered[0].version, ordered


@dataclass(frozen=True, order=True, slots=True)
class PackageReference:
    """Dependency target before owner resolution; repository is optional."""

    ecosystem: Ecosystem
    name: str
    repository_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.ecosystem, Ecosystem):
            raise WorkspaceReleaseError("package reference ecosystem must be supported")
        object.__setattr__(
            self, "name", _normalize_package_name(self.ecosystem, self.name)
        )
        if self.repository_id is not None:
            object.__setattr__(
                self, "repository_id", canonical_repository_id(self.repository_id)
            )


@dataclass(frozen=True, order=True, slots=True)
class DependencySpec:
    """One package dependency as read from project metadata or an overlay."""

    target: PackageReference
    floor: VersionFloor | None = None
    source: str = "metadata"

    def __post_init__(self) -> None:
        if not isinstance(self.target, PackageReference):
            raise WorkspaceReleaseError("dependency target must be a PackageReference")
        if self.floor is not None and not isinstance(self.floor, VersionFloor):
            raise WorkspaceReleaseError("dependency floor must be a VersionFloor")
        object.__setattr__(
            self, "source", _bounded_text(self.source, "dependency source")
        )


@dataclass(frozen=True, order=True, slots=True)
class PackageRecord:
    """Immutable package metadata collected from one repository."""

    key: PackageKey
    version: Version
    version_sources: tuple[VersionSource, ...]
    dependencies: tuple[DependencySpec, ...] = ()
    metadata_files: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.key, PackageKey):
            raise WorkspaceReleaseError("package record key must be a PackageKey")
        if not isinstance(self.version, Version):
            raise WorkspaceReleaseError("package record version must be a Version")
        source_values = _typed_sequence(
            self.version_sources,
            "package version sources",
            VersionSource,
            max_items=MAX_STRING_LENGTH,
        )
        resolved, sources = resolve_version_sources(self.key, source_values)
        if resolved != self.version:
            raise GraphValidationError(
                (
                    Diagnostic(
                        code=GraphDiagnosticCode.CONFLICTING_VERSION_SOURCE,
                        subject=self.key.value,
                        message="package version disagrees with version sources",
                        details=(("record", self.version.value),),
                    ),
                )
            )
        object.__setattr__(self, "version_sources", sources)
        dependency_values = _typed_sequence(
            self.dependencies,
            "package dependencies",
            DependencySpec,
            max_items=MAX_EDGES,
        )
        object.__setattr__(
            self,
            "dependencies",
            tuple(
                sorted(
                    dependency_values,
                    key=lambda item: (
                        item.target.ecosystem.value,
                        item.target.name,
                        item.target.repository_id or "",
                        item.floor.value if item.floor else "",
                        item.source,
                    ),
                )
            ),
        )
        metadata_values = _bounded_sequence(
            self.metadata_files,
            "package metadata files",
            max_items=MAX_STRING_LENGTH,
        )
        if any(not isinstance(item, str) for item in metadata_values):
            raise WorkspaceReleaseError("package metadata files must be strings")
        object.__setattr__(
            self,
            "metadata_files",
            tuple(
                sorted(
                    set(
                        _bounded_text(item, "package metadata file")
                        for item in metadata_values
                    )
                )
            ),
        )


@dataclass(frozen=True, order=True, slots=True)
class ProjectRecord:
    """One canonical repository and its package metadata."""

    repository_id: str
    tree_sha: str = ""
    packages: tuple[PackageRecord, ...] = ()
    metadata_files: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "repository_id", canonical_repository_id(self.repository_id)
        )
        if self.tree_sha:
            value = _bounded_text(self.tree_sha, "tree SHA", max_length=64)
            if _SHA.fullmatch(value) is None:
                raise WorkspaceReleaseError(
                    "tree SHA must be a full hexadecimal Git SHA"
                )
            object.__setattr__(self, "tree_sha", value.lower())
        package_values = _typed_sequence(
            self.packages,
            "project packages",
            PackageRecord,
            max_items=MAX_PACKAGES,
        )
        packages = tuple(sorted(package_values, key=lambda item: item.key.value))
        for package in packages:
            if package.key.repository_id != self.repository_id:
                raise WorkspaceReleaseError(
                    "package identity must use its owning project's repository identity"
                )
        object.__setattr__(self, "packages", packages)
        metadata_values = _bounded_sequence(
            self.metadata_files,
            "project metadata files",
            max_items=MAX_STRING_LENGTH,
        )
        if any(not isinstance(item, str) for item in metadata_values):
            raise WorkspaceReleaseError("project metadata files must be strings")
        object.__setattr__(
            self,
            "metadata_files",
            tuple(
                sorted(
                    set(
                        _bounded_text(item, "project metadata file")
                        for item in metadata_values
                    )
                )
            ),
        )

    @property
    def project_id(self) -> str:
        return self.repository_id


@dataclass(frozen=True, order=True, slots=True)
class DependencyEdge:
    """A resolved package edge with its provenance and optional floor."""

    dependent: PackageKey
    dependency: PackageKey
    floor: VersionFloor | None = None
    source: str = "metadata"
    confidence: EdgeConfidence = EdgeConfidence.EXPLICIT

    def __post_init__(self) -> None:
        if not isinstance(self.dependent, PackageKey) or not isinstance(
            self.dependency, PackageKey
        ):
            raise WorkspaceReleaseError(
                "dependency edge endpoints must be PackageKey values"
            )
        if self.floor is not None and not isinstance(self.floor, VersionFloor):
            raise WorkspaceReleaseError("dependency edge floor must be a VersionFloor")
        if not isinstance(self.confidence, EdgeConfidence):
            raise WorkspaceReleaseError("dependency edge confidence must be supported")
        if self.dependent == self.dependency:
            raise WorkspaceReleaseError("dependency graph cannot contain self-edges")
        object.__setattr__(self, "source", _bounded_text(self.source, "edge source"))

    @property
    def dependent_project_id(self) -> str:
        return self.dependent.repository_id

    @property
    def dependency_project_id(self) -> str:
        return self.dependency.repository_id

    @property
    def value(self) -> str:
        floor = self.floor.value if self.floor else ""
        return f"{self.dependent.value}->{self.dependency.value}{floor}"


@dataclass(frozen=True, order=True, slots=True)
class FloorRewrite:
    """Pure old/new floor data; applying it is owned by a later checkpoint."""

    dependent: PackageKey
    dependency: PackageKey
    old_floor: VersionFloor
    new_floor: VersionFloor
    source: str = "metadata"

    def __post_init__(self) -> None:
        if not isinstance(self.dependent, PackageKey) or not isinstance(
            self.dependency, PackageKey
        ):
            raise WorkspaceReleaseError(
                "floor rewrite endpoints must be PackageKey values"
            )
        if not isinstance(self.old_floor, VersionFloor) or not isinstance(
            self.new_floor, VersionFloor
        ):
            raise WorkspaceReleaseError(
                "floor rewrite values must be VersionFloor values"
            )
        object.__setattr__(self, "source", _bounded_text(self.source, "floor source"))


class ReleaseStage(StrEnum):
    """C-11 stage labels; execution is intentionally out of scope here."""

    VALIDATE = "validate"
    BUMP = "bump"
    BUILD = "build"
    PACKAGE = "package"
    LAND = "land"
    PUSH = "push"


@dataclass(frozen=True, order=True, slots=True)
class PlanStage:
    """An immutable stage declaration without a WorkItem or executor."""

    stage_id: str
    stage: ReleaseStage
    project_id: str
    depends_on: tuple[str, ...] = ()
    requires_consent: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "stage_id", _bounded_text(self.stage_id, "stage ID"))
        if not isinstance(self.stage, ReleaseStage):
            raise WorkspaceReleaseError("stage must use a supported release stage")
        object.__setattr__(self, "project_id", canonical_repository_id(self.project_id))
        dependency_values = _bounded_sequence(
            self.depends_on, "stage dependencies", max_items=MAX_PLAN_STAGES
        )
        dependencies = tuple(
            _bounded_text(dependency, "stage dependency ID")
            for dependency in dependency_values
        )
        if len(dependencies) != len(set(dependencies)):
            raise WorkspaceReleaseError("stage dependencies must not be duplicated")
        object.__setattr__(self, "depends_on", tuple(sorted(dependencies)))
        object.__setattr__(
            self,
            "requires_consent",
            _bounded_bool(self.requires_consent, "requires_consent"),
        )
        if self.stage == ReleaseStage.PUSH and not self.requires_consent:
            raise WorkspaceReleaseError("push stages require explicit consent")


@dataclass(frozen=True, slots=True)
class WorkspaceReleasePlan:
    """Frozen C-11 plan payload, containing no executable command or mutation."""

    workspace_id: str
    source_sha: str
    selected_projects: tuple[str, ...]
    projects: tuple[ProjectRecord, ...]
    edges: tuple[DependencyEdge, ...] = ()
    floor_rewrites: tuple[FloorRewrite, ...] = ()
    stages: tuple[PlanStage, ...] = ()
    parallel_groups: tuple[tuple[str, ...], ...] = ()
    allow_push: bool = False
    plan_digest: str = ""
    contract_version: int = C11_CONTRACT_VERSION

    def _normalize_identity_fields(self) -> None:
        """Verbatim relocation of ``__post_init__``'s workspace_id/
        source_sha/contract_version normalization and checks; no side
        effect, order, or condition changed."""

        object.__setattr__(
            self, "workspace_id", _bounded_text(self.workspace_id, "workspace ID")
        )
        object.__setattr__(
            self, "source_sha", _bounded_text(self.source_sha, "source SHA")
        )
        if _SHA.fullmatch(self.source_sha) is None:
            raise WorkspaceReleaseError("source SHA must be a full hexadecimal Git SHA")
        object.__setattr__(self, "source_sha", self.source_sha.lower())
        if (
            isinstance(self.contract_version, bool)
            or not isinstance(self.contract_version, int)
            or self.contract_version != C11_CONTRACT_VERSION
        ):
            raise WorkspaceReleaseError("unsupported C-11 contract version")

    def _normalize_selected_and_projects(
        self,
    ) -> tuple[tuple[str, ...], dict[str, ProjectRecord]]:
        """Verbatim relocation of ``__post_init__``'s selected_projects/
        projects/allow_push normalization, the duplicate-project check, and
        the selected-vs-frozen-records match check; no side effect, order,
        or condition changed. Returns ``(selected, project_map)``."""

        selected_values = _typed_sequence(
            self.selected_projects,
            "selected projects",
            str,
            max_items=MAX_PROJECTS,
        )
        project_values = _typed_sequence(
            self.projects,
            "release plan projects",
            ProjectRecord,
            max_items=MAX_PROJECTS,
        )
        if not selected_values or not project_values:
            raise WorkspaceReleaseError("release plan must select at least one project")
        object.__setattr__(
            self, "allow_push", _bounded_bool(self.allow_push, "allow_push")
        )
        project_map = {project.project_id: project for project in project_values}
        if len(project_map) != len(project_values):
            raise GraphValidationError(
                (
                    Diagnostic(
                        GraphDiagnosticCode.DUPLICATE_PROJECT,
                        "workspace-release-plan",
                        "projects must have unique canonical repository identities",
                    ),
                )
            )
        selected = tuple(
            sorted(canonical_repository_id(project) for project in selected_values)
        )
        if selected != tuple(sorted(project_map)):
            raise WorkspaceReleaseError(
                "selected_projects must exactly match the frozen project records"
            )
        object.__setattr__(self, "selected_projects", selected)
        object.__setattr__(
            self, "projects", tuple(project_map[key] for key in selected)
        )
        return selected, project_map

    def _normalize_and_validate_packages(self) -> dict[str, PackageKey]:
        """Verbatim relocation of ``__post_init__``'s package_map build and
        duplicate-package detection (reads ``self.projects`` as already
        normalized by ``_normalize_selected_and_projects``); no side effect,
        order, or condition changed. Returns ``package_map``."""

        package_map: dict[str, PackageKey] = {}
        duplicate_packages: list[Diagnostic] = []
        for project in self.projects:
            for package in project.packages:
                package_id = package.key.value
                if package_id in package_map:
                    duplicate_packages.append(
                        Diagnostic(
                            GraphDiagnosticCode.DUPLICATE_PACKAGE,
                            package_id,
                            "frozen plan contains a duplicate package identity",
                        )
                    )
                else:
                    package_map[package_id] = package.key
        if duplicate_packages:
            raise GraphValidationError(duplicate_packages)
        return package_map

    def _normalize_and_validate_edges(
        self, package_map: dict[str, PackageKey], selected: tuple[str, ...]
    ) -> None:
        """Verbatim relocation of ``__post_init__``'s edges normalization
        and per-edge checks; no side effect, order, or condition changed."""

        edge_values = _typed_sequence(
            self.edges,
            "release plan edges",
            DependencyEdge,
            max_items=MAX_EDGES,
        )
        object.__setattr__(self, "edges", _normalize_plan_edges(edge_values))
        for edge in self.edges:
            if edge.dependent.value not in package_map:
                raise WorkspaceReleaseError(
                    "release plan edge dependent package is not frozen"
                )
            if edge.dependency.value not in package_map:
                raise WorkspaceReleaseError(
                    "release plan edge dependency package is not frozen"
                )
            if {
                edge.dependent_project_id,
                edge.dependency_project_id,
            } - set(selected):
                raise WorkspaceReleaseError(
                    "release plan edge names an unselected project"
                )

    def _normalize_and_validate_rewrites(
        self, package_map: dict[str, PackageKey], selected: tuple[str, ...]
    ) -> None:
        """Verbatim relocation of ``__post_init__``'s floor_rewrites
        normalization and per-rewrite checks; no side effect, order, or
        condition changed."""

        rewrite_values = _typed_sequence(
            self.floor_rewrites,
            "release plan floor rewrites",
            FloorRewrite,
            max_items=MAX_EDGES,
        )
        object.__setattr__(
            self,
            "floor_rewrites",
            _normalize_plan_rewrites(rewrite_values),
        )
        for rewrite in self.floor_rewrites:
            if rewrite.dependent.value not in package_map:
                raise WorkspaceReleaseError(
                    "release plan floor rewrite dependent package is not frozen"
                )
            if rewrite.dependency.value not in package_map:
                raise WorkspaceReleaseError(
                    "release plan floor rewrite dependency package is not frozen"
                )
            if {
                rewrite.dependent.repository_id,
                rewrite.dependency.repository_id,
            } - set(selected):
                raise WorkspaceReleaseError(
                    "release plan floor rewrite names an unselected project"
                )

    def _normalize_and_validate_stages(self, selected: tuple[str, ...]) -> None:
        """Verbatim relocation of ``__post_init__``'s stages normalization,
        cardinality/uniqueness checks, per-stage checks, and the
        ``_validate_stage_dag`` call; no side effect, order, or condition
        changed."""

        stage_values = _typed_sequence(
            self.stages,
            "release plan stages",
            PlanStage,
            max_items=MAX_PLAN_STAGES,
        )
        object.__setattr__(
            self,
            "stages",
            tuple(sorted(stage_values, key=lambda stage: stage.stage_id)),
        )
        if len(self.stages) > MAX_PLAN_STAGES:
            raise WorkspaceReleaseError("release plan stage count exceeds the bound")
        stage_ids = [stage.stage_id for stage in self.stages]
        if len(stage_ids) != len(set(stage_ids)):
            raise WorkspaceReleaseError("release plan stage IDs must be unique")
        stage_id_set = set(stage_ids)
        for stage in self.stages:
            if stage.project_id not in selected:
                raise WorkspaceReleaseError(
                    "release plan stage names an unselected project"
                )
            if stage.stage == ReleaseStage.PUSH and not self.allow_push:
                raise WorkspaceReleaseError("push stage requires plan push consent")
            if stage.stage_id in stage.depends_on:
                raise WorkspaceReleaseError(
                    "release plan stage cannot depend on itself"
                )
            if set(stage.depends_on) - stage_id_set:
                raise WorkspaceReleaseError(
                    "release plan stage depends on an unknown stage"
                )
        _validate_stage_dag(self.stages)

    def _normalize_and_validate_parallel_groups(
        self, selected: tuple[str, ...]
    ) -> tuple[tuple[str, ...], ...]:
        """Verbatim relocation of ``__post_init__``'s parallel_groups
        normalization and per-group checks; no side effect, order, or
        condition changed. Returns ``normalized_parallel_groups``."""

        group_values = _bounded_sequence(
            self.parallel_groups,
            "release plan parallel groups",
            max_items=MAX_PROJECTS,
        )
        if not group_values:
            raise WorkspaceReleaseError(
                "release plan parallel groups must be complete and non-empty"
            )
        normalized_groups: list[tuple[str, ...]] = []
        for group in group_values:
            members = _typed_sequence(
                group,
                "release plan parallel group",
                str,
                max_items=MAX_PROJECTS,
            )
            normalized = tuple(canonical_repository_id(project) for project in members)
            if not normalized:
                raise WorkspaceReleaseError(
                    "release plan parallel groups must not contain empty groups"
                )
            if len(normalized) != len(set(normalized)):
                raise WorkspaceReleaseError(
                    "release plan parallel groups must not duplicate projects"
                )
            if normalized != tuple(sorted(normalized)):
                raise WorkspaceReleaseError(
                    "release plan parallel group members must be canonical and ordered"
                )
            normalized_groups.append(normalized)
        normalized_parallel_groups = tuple(normalized_groups)
        object.__setattr__(self, "parallel_groups", normalized_parallel_groups)
        return normalized_parallel_groups

    def _validate_parallel_groups_against_dependencies(
        self,
        selected: tuple[str, ...],
        normalized_parallel_groups: tuple[tuple[str, ...], ...],
    ) -> None:
        """Verbatim relocation of ``__post_init__``'s grouped-projects
        checks and the deterministic-dependency-order match against
        ``_topological_groups``; no side effect, order, or condition
        changed."""

        grouped_projects = [
            project for group in self.parallel_groups for project in group
        ]
        if any(project not in selected for project in grouped_projects):
            raise WorkspaceReleaseError("parallel groups name an unselected project")
        if len(grouped_projects) != len(set(grouped_projects)):
            raise WorkspaceReleaseError("parallel groups must not repeat a project")
        project_edges = tuple(
            sorted(
                {
                    (edge.dependent_project_id, edge.dependency_project_id)
                    for edge in self.edges
                    if edge.dependent_project_id != edge.dependency_project_id
                }
            )
        )
        expected_groups, cycle_diagnostics = _topological_groups(
            selected, project_edges
        )
        if cycle_diagnostics:
            raise GraphValidationError(cycle_diagnostics)
        if normalized_parallel_groups != expected_groups:
            raise WorkspaceReleaseError(
                "release plan parallel groups must match deterministic dependency order"
            )

    def _normalize_and_validate_digest(self) -> None:
        """Verbatim relocation of ``__post_init__``'s plan_digest type
        check and the digest-verify-or-compute branch; no side effect,
        order, or condition changed."""

        if not isinstance(self.plan_digest, str):
            raise WorkspaceReleaseError("plan digest must be a string")
        if self.plan_digest:
            digest = _bounded_text(self.plan_digest, "plan digest", max_length=64)
            if re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None:
                raise WorkspaceReleaseError("plan digest must be a SHA-256 digest")
            object.__setattr__(self, "plan_digest", digest.lower())
            expected = plan_digest(self)
            if self.plan_digest != expected:
                raise WorkspaceReleaseError(
                    "plan digest does not match frozen contents"
                )
        else:
            object.__setattr__(self, "plan_digest", plan_digest(self))

    def __post_init__(self) -> None:
        self._normalize_identity_fields()
        selected, _project_map = self._normalize_selected_and_projects()
        package_map = self._normalize_and_validate_packages()
        self._normalize_and_validate_edges(package_map, selected)
        self._normalize_and_validate_rewrites(package_map, selected)
        self._normalize_and_validate_stages(selected)
        normalized_parallel_groups = self._normalize_and_validate_parallel_groups(
            selected
        )
        self._validate_parallel_groups_against_dependencies(
            selected, normalized_parallel_groups
        )
        self._normalize_and_validate_digest()

    def canonical_payload(self, *, include_digest: bool = False) -> dict[str, object]:
        payload: dict[str, object] = {
            "contract_version": self.contract_version,
            "workspace_id": self.workspace_id,
            "source_sha": self.source_sha.lower(),
            "selected_projects": self.selected_projects,
            "projects": [_project_payload(project) for project in self.projects],
            "edges": [_edge_payload(edge) for edge in self.edges],
            "floor_rewrites": [
                _floor_rewrite_payload(item) for item in self.floor_rewrites
            ],
            "stages": [_stage_payload(stage) for stage in self.stages],
            "parallel_groups": self.parallel_groups,
            "allow_push": self.allow_push,
        }
        if include_digest:
            payload["plan_digest"] = self.plan_digest
        return payload


@dataclass(frozen=True, slots=True)
class DependencyGraph:
    """Deterministic package and project topology produced by the pure builder."""

    projects: tuple[ProjectRecord, ...]
    packages: tuple[PackageRecord, ...]
    edges: tuple[DependencyEdge, ...]
    project_edges: tuple[tuple[str, str], ...]
    parallel_groups: tuple[tuple[str, ...], ...]
    digest: str

    def _normalize_graph_project_edge(
        self,
        raw_pair: object,
        index: int,
        seen: set[tuple[str, str]],
    ) -> tuple[str, str]:
        """Verbatim relocation of the per-item body of ``__post_init__``'s
        project-edge normalization loop; no side effect, order, or
        condition changed."""

        pair = _bounded_sequence(
            raw_pair,
            f"graph project edge {index}",
            max_items=2,
        )
        if len(pair) != 2 or any(not isinstance(item, str) for item in pair):
            raise WorkspaceReleaseError(
                "graph project edges must contain two string endpoints"
            )
        dependent, dependency = cast(tuple[str, str], pair)
        canonical_pair = (
            canonical_repository_id(dependent),
            canonical_repository_id(dependency),
        )
        if canonical_pair[0] == canonical_pair[1]:
            raise WorkspaceReleaseError(
                "graph project edges must not contain self edges"
            )
        if canonical_pair in seen:
            raise WorkspaceReleaseError("graph project edges must not duplicate")
        return canonical_pair

    def _normalize_graph_project_edges(
        self, project_edge_values: tuple[object, ...]
    ) -> tuple[tuple[str, str], ...]:
        """Verbatim relocation of ``__post_init__``'s project-edge
        normalization loop; no side effect, order, or condition changed."""

        project_edges: list[tuple[str, str]] = []
        project_edge_set: set[tuple[str, str]] = set()
        for index, raw_pair in enumerate(project_edge_values):
            canonical_pair = self._normalize_graph_project_edge(
                raw_pair, index, project_edge_set
            )
            project_edge_set.add(canonical_pair)
            project_edges.append(canonical_pair)
        return tuple(project_edges)

    def _normalize_graph_parallel_group(
        self,
        raw_group: object,
        index: int,
        grouped_projects: set[str],
    ) -> tuple[str, ...]:
        """Verbatim relocation of the per-item body of ``__post_init__``'s
        parallel-group normalization loop; no side effect, order, or
        condition changed."""

        group = _bounded_sequence(
            raw_group,
            f"graph parallel group {index}",
            max_items=MAX_PROJECTS,
        )
        if not group or any(not isinstance(item, str) for item in group):
            raise WorkspaceReleaseError(
                "graph parallel groups must contain non-empty string groups"
            )
        members = tuple(canonical_repository_id(cast(str, item)) for item in group)
        if members != tuple(sorted(members)):
            raise WorkspaceReleaseError(
                "graph parallel group members must be canonical and ordered"
            )
        if len(members) != len(set(members)) or set(members) & grouped_projects:
            raise WorkspaceReleaseError(
                "graph parallel groups must not duplicate projects"
            )
        return members

    def _normalize_graph_parallel_groups(
        self, group_values: tuple[object, ...]
    ) -> tuple[tuple[str, ...], ...]:
        """Verbatim relocation of ``__post_init__``'s parallel-group
        normalization loop; no side effect, order, or condition changed."""

        groups: list[tuple[str, ...]] = []
        grouped_projects: set[str] = set()
        for index, raw_group in enumerate(group_values):
            members = self._normalize_graph_parallel_group(
                raw_group, index, grouped_projects
            )
            grouped_projects.update(members)
            groups.append(members)
        return tuple(groups)

    def __post_init__(self) -> None:
        projects = _typed_sequence(
            self.projects,
            "graph projects",
            ProjectRecord,
            max_items=MAX_PROJECTS,
        )
        packages = _typed_sequence(
            self.packages,
            "graph packages",
            PackageRecord,
            max_items=MAX_PACKAGES,
        )
        edges = _typed_sequence(
            self.edges,
            "graph edges",
            DependencyEdge,
            max_items=MAX_EDGES,
        )
        project_edge_values = _bounded_sequence(
            self.project_edges,
            "graph project edges",
            max_items=MAX_EDGES,
        )
        project_edges = self._normalize_graph_project_edges(project_edge_values)

        group_values = _bounded_sequence(
            self.parallel_groups,
            "graph parallel groups",
            max_items=MAX_PROJECTS,
        )
        groups = self._normalize_graph_parallel_groups(group_values)

        digest = _bounded_text(self.digest, "graph digest", max_length=64)
        if re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None:
            raise WorkspaceReleaseError("graph digest must be a SHA-256 digest")
        object.__setattr__(
            self, "projects", tuple(sorted(projects, key=lambda item: item.project_id))
        )
        object.__setattr__(
            self, "packages", tuple(sorted(packages, key=lambda item: item.key.value))
        )
        object.__setattr__(self, "edges", tuple(sorted(edges, key=_edge_sort_key)))
        object.__setattr__(self, "project_edges", tuple(sorted(project_edges)))
        object.__setattr__(self, "parallel_groups", tuple(groups))
        object.__setattr__(self, "digest", digest.lower())

    def canonical_payload(self) -> dict[str, object]:
        return {
            "projects": [_project_payload(project) for project in self.projects],
            "packages": [_package_payload(package) for package in self.packages],
            "edges": [_edge_payload(edge) for edge in self.edges],
            "project_edges": self.project_edges,
            "parallel_groups": self.parallel_groups,
        }


@dataclass(frozen=True, slots=True)
class LegacyPhase:
    """Read-only compatibility projection of one existing phase declaration."""

    name: str
    phase: int
    project_references: tuple[str, ...] = ()
    bulk_bump: bool = False
    bulk_push: bool = False
    wait_minutes: int = 0

    def _validate_phase_number(self) -> None:
        """Verbatim relocation of ``__post_init__``'s ``phase`` check; no
        side effect, order, or condition changed."""

        if (
            isinstance(self.phase, bool)
            or not isinstance(self.phase, int)
            or self.phase < 1
        ):
            raise WorkspaceReleaseError("phase number must be positive")

    def _normalize_phase_project_references(self) -> tuple[str, ...]:
        """Verbatim relocation of ``__post_init__``'s
        ``project_references`` normalization; no side effect, order, or
        condition changed."""

        references = _bounded_sequence(
            self.project_references,
            "phase project references",
            max_items=MAX_PROJECTS,
        )
        if any(not isinstance(item, str) for item in references):
            raise WorkspaceReleaseError("phase project references must be strings")
        normalized_references = tuple(
            _bounded_text(item, "phase project reference")
            for item in cast(tuple[str, ...], references)
        )
        if len(normalized_references) != len(set(normalized_references)):
            raise WorkspaceReleaseError("phase project references must be unique")
        return normalized_references

    def _validate_phase_flags(self) -> None:
        """Verbatim relocation of ``__post_init__``'s bulk-flag and
        ``wait_minutes`` checks; no side effect, order, or condition
        changed."""

        if not isinstance(self.bulk_bump, bool) or not isinstance(self.bulk_push, bool):
            raise WorkspaceReleaseError("phase bulk flags must be booleans")
        if (
            isinstance(self.wait_minutes, bool)
            or not isinstance(self.wait_minutes, int)
            or self.wait_minutes < 0
        ):
            raise WorkspaceReleaseError("phase wait_minutes must be non-negative")

    def __post_init__(self) -> None:
        name = _bounded_text(self.name, "phase name")
        self._validate_phase_number()
        normalized_references = self._normalize_phase_project_references()
        self._validate_phase_flags()
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "project_references", normalized_references)


@dataclass(frozen=True, slots=True)
class LegacyPhaseManifest:
    """Immutable view of the current phase manifest during shadow operation."""

    phases: tuple[LegacyPhase, ...]

    def __post_init__(self) -> None:
        phases = _typed_sequence(
            self.phases,
            "phase manifest phases",
            LegacyPhase,
            max_items=MAX_PLAN_STAGES,
        )
        object.__setattr__(
            self,
            "phases",
            tuple(sorted(phases, key=lambda item: (item.phase, item.name))),
        )


def _package_payload(package: PackageRecord) -> dict[str, object]:
    return {
        "key": package.key.value,
        "version": package.version.value,
        "version_sources": [
            {"location": source.location, "version": source.version.value}
            for source in package.version_sources
        ],
        "dependencies": [
            {
                "ecosystem": dependency.target.ecosystem.value,
                "name": dependency.target.name,
                "repository_id": dependency.target.repository_id,
                "floor": dependency.floor.value if dependency.floor else None,
                "source": dependency.source,
            }
            for dependency in package.dependencies
        ],
        "metadata_files": package.metadata_files,
    }


def _project_payload(project: ProjectRecord) -> dict[str, object]:
    return {
        "repository_id": project.repository_id,
        "tree_sha": project.tree_sha.lower(),
        "packages": [_package_payload(package) for package in project.packages],
        "metadata_files": project.metadata_files,
    }


def _edge_payload(edge: DependencyEdge) -> dict[str, object]:
    return {
        "dependent": edge.dependent.value,
        "dependency": edge.dependency.value,
        "floor": edge.floor.value if edge.floor else None,
        "source": edge.source,
        "confidence": edge.confidence.value,
    }


def _floor_rewrite_payload(item: FloorRewrite) -> dict[str, object]:
    return {
        "dependent": item.dependent.value,
        "dependency": item.dependency.value,
        "old_floor": item.old_floor.value,
        "new_floor": item.new_floor.value,
        "source": item.source,
    }


def _stage_payload(stage: PlanStage) -> dict[str, object]:
    return {
        "stage_id": stage.stage_id,
        "stage": stage.stage.value,
        "project_id": stage.project_id,
        "depends_on": stage.depends_on,
        "requires_consent": stage.requires_consent,
    }


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def plan_digest(plan: WorkspaceReleasePlan) -> str:
    """Hash a frozen plan without recursively hashing its digest field."""

    return hashlib.sha256(
        _canonical_json(plan.canonical_payload()).encode()
    ).hexdigest()


def _edge_sort_key(edge: DependencyEdge) -> tuple[str, str, str, str, str]:
    return (
        edge.dependent.value,
        edge.dependency.value,
        edge.floor.value if edge.floor else "",
        edge.source,
        edge.confidence.value,
    )


def _duplicate_edge_diagnostic(
    endpoint: tuple[str, str], candidates: list[DependencyEdge]
) -> Diagnostic:
    """Verbatim relocation of the per-endpoint diagnostic body of
    ``_normalize_plan_edges``'s duplicate-detection loop; no side effect,
    order, or condition changed."""

    details = tuple(
        (
            f"edge_{index}",
            f"{edge.floor.value if edge.floor else ''}|{edge.source}|{edge.confidence.value}",
        )
        for index, edge in enumerate(candidates)
    )
    floor_values = {edge.floor.value if edge.floor else "" for edge in candidates}
    code = (
        GraphDiagnosticCode.CONFLICTING_FLOOR
        if len(floor_values) > 1
        else GraphDiagnosticCode.DUPLICATE_EDGE
    )
    return Diagnostic(
        code,
        f"{endpoint[0]}->{endpoint[1]}",
        "frozen plan declares duplicate dependency endpoints",
        details,
    )


def _normalize_plan_edges(
    values: Iterable[DependencyEdge],
) -> tuple[DependencyEdge, ...]:
    """Sort plan edges canonically and refuse duplicate endpoint declarations."""

    ordered = tuple(sorted(values, key=_edge_sort_key))
    grouped: dict[tuple[str, str], list[DependencyEdge]] = {}
    for edge in ordered:
        grouped.setdefault((edge.dependent.value, edge.dependency.value), []).append(
            edge
        )
    diagnostics = [
        _duplicate_edge_diagnostic(endpoint, grouped[endpoint])
        for endpoint in sorted(grouped)
        if len(grouped[endpoint]) > 1
    ]
    if diagnostics:
        raise GraphValidationError(diagnostics)
    return ordered


def _normalize_plan_rewrites(
    values: Iterable[FloorRewrite],
) -> tuple[FloorRewrite, ...]:
    """Sort floor rewrites canonically and refuse endpoint collisions."""

    ordered = tuple(
        sorted(
            values,
            key=lambda item: (
                item.dependent.value,
                item.dependency.value,
                item.old_floor.value,
                item.new_floor.value,
                item.source,
            ),
        )
    )
    grouped: dict[tuple[str, str], list[FloorRewrite]] = {}
    for rewrite in ordered:
        grouped.setdefault(
            (rewrite.dependent.value, rewrite.dependency.value), []
        ).append(rewrite)
    diagnostics: list[Diagnostic] = []
    for endpoint in sorted(grouped):
        candidates = grouped[endpoint]
        if len(candidates) <= 1:
            continue
        details = tuple(
            (
                f"rewrite_{index}",
                f"{item.old_floor.value}->{item.new_floor.value}|{item.source}",
            )
            for index, item in enumerate(candidates)
        )
        old_new = {(item.old_floor.value, item.new_floor.value) for item in candidates}
        code = (
            GraphDiagnosticCode.DUPLICATE_REWRITE
            if len(old_new) == 1
            else GraphDiagnosticCode.CONFLICTING_REWRITE
        )
        diagnostics.append(
            Diagnostic(
                code,
                f"{endpoint[0]}->{endpoint[1]}",
                "frozen plan declares duplicate floor rewrite endpoints",
                details,
            )
        )
    if diagnostics:
        raise GraphValidationError(diagnostics)
    return ordered


def _validate_stage_dag(stages: tuple[PlanStage, ...]) -> None:
    """Refuse cycles in the immutable stage dependency declarations."""

    dependencies = {stage.stage_id: set(stage.depends_on) for stage in stages}
    remaining = set(dependencies)
    while remaining:
        ready = tuple(
            sorted(stage_id for stage_id in remaining if not dependencies[stage_id])
        )
        if not ready:
            cycle = _cycle_path(remaining, dependencies)
            raise GraphValidationError(
                (
                    Diagnostic(
                        GraphDiagnosticCode.CYCLE,
                        "release plan stages",
                        "release stage declarations contain a cycle",
                        (("path", " -> ".join(cycle)),),
                    ),
                )
            )
        for stage_id in ready:
            remaining.remove(stage_id)
            for dependents in dependencies.values():
                dependents.discard(stage_id)


def _sorted_diagnostics(diagnostics: Iterable[Diagnostic]) -> tuple[Diagnostic, ...]:
    return tuple(
        sorted(
            diagnostics,
            key=lambda item: (
                item.code.value,
                item.subject,
                item.message,
                item.details,
            ),
        )
    )


def _normalize_graph_projects(
    projects: Iterable[ProjectRecord],
) -> tuple[ProjectRecord, ...]:
    """Verbatim relocation of ``build_dependency_graph``'s project-input
    normalization (bounded copy, type check, deterministic sort, and
    cardinality bound); no side effect, order, or condition changed."""

    project_values = cast(
        tuple[ProjectRecord, ...],
        _bounded_sequence(
            projects,
            "workspace projects",
            max_items=MAX_PROJECTS,
        ),
    )
    if any(not isinstance(project, ProjectRecord) for project in project_values):
        raise WorkspaceReleaseError("workspace projects must be ProjectRecord values")
    project_values = tuple(
        sorted(
            project_values,
            key=lambda project: (
                project.project_id,
                project.tree_sha,
                tuple(
                    (
                        package.key.value,
                        package.version.value,
                        tuple(
                            (source.location, source.version.value)
                            for source in package.version_sources
                        ),
                    )
                    for package in project.packages
                ),
            ),
        )
    )
    if len(project_values) > MAX_PROJECTS:
        raise WorkspaceReleaseError("workspace project count exceeds the bound")
    return project_values


def _normalize_graph_overlay_edges(
    overlay_edges: Iterable[DependencyEdge],
) -> tuple[DependencyEdge, ...]:
    """Verbatim relocation of ``build_dependency_graph``'s overlay-edge
    input normalization (bounded copy, type check, deterministic sort, and
    cardinality bound); no side effect, order, or condition changed."""

    overlay_values = cast(
        tuple[DependencyEdge, ...],
        _bounded_sequence(
            overlay_edges,
            "workspace overlay edges",
            max_items=MAX_EDGES,
        ),
    )
    if any(not isinstance(edge, DependencyEdge) for edge in overlay_values):
        raise WorkspaceReleaseError(
            "workspace overlay edges must be DependencyEdge values"
        )
    overlay_values = tuple(sorted(overlay_values, key=_edge_sort_key))
    if len(overlay_values) > MAX_EDGES:
        raise WorkspaceReleaseError("workspace overlay edge count exceeds the bound")
    return overlay_values


def _build_graph_project_map(
    project_values: tuple[ProjectRecord, ...],
) -> tuple[dict[str, ProjectRecord], list[Diagnostic]]:
    """Verbatim relocation of ``build_dependency_graph``'s project-map
    construction and duplicate-project detection loop; no side effect,
    order, or condition changed."""

    diagnostics: list[Diagnostic] = []
    project_map: dict[str, ProjectRecord] = {}
    for project in project_values:
        if project.project_id in project_map:
            diagnostics.append(
                Diagnostic(
                    GraphDiagnosticCode.DUPLICATE_PROJECT,
                    project.project_id,
                    "canonical repository identity appears more than once",
                )
            )
        else:
            project_map[project.project_id] = project
    return project_map, diagnostics


def _build_graph_package_map_and_owners(
    project_map: dict[str, ProjectRecord],
) -> tuple[
    dict[str, PackageRecord],
    dict[tuple[Ecosystem, str], list[PackageKey]],
    list[Diagnostic],
]:
    """Verbatim relocation of ``build_dependency_graph``'s package-map and
    owner-index construction (including the duplicate-package detection and
    the cardinality bound), and the owners sort pass; no side effect,
    order, or condition changed."""

    diagnostics: list[Diagnostic] = []
    package_map: dict[str, PackageRecord] = {}
    owners: dict[tuple[Ecosystem, str], list[PackageKey]] = {}
    for project in sorted(project_map.values(), key=lambda item: item.project_id):
        for package in project.packages:
            key = package.key.value
            if key in package_map:
                diagnostics.append(
                    Diagnostic(
                        GraphDiagnosticCode.DUPLICATE_PACKAGE,
                        key,
                        "package identity appears more than once",
                    )
                )
                continue
            package_map[key] = package
            owners.setdefault((package.key.ecosystem, package.key.name), []).append(
                package.key
            )
    if len(package_map) > MAX_PACKAGES:
        raise WorkspaceReleaseError("workspace package count exceeds the bound")
    for owner_key in owners:
        owners[owner_key].sort(key=lambda item: item.value)
    return package_map, owners, diagnostics


def _index_overlay_edges_by_reference(
    overlay_values: tuple[DependencyEdge, ...],
) -> dict[tuple[str, Ecosystem, str], list[DependencyEdge]]:
    """Verbatim relocation of ``build_dependency_graph``'s
    ``overlay_by_reference`` index construction loop; no side effect,
    order, or condition changed."""

    overlay_by_reference: dict[tuple[str, Ecosystem, str], list[DependencyEdge]] = {}
    for edge in overlay_values:
        overlay_by_reference.setdefault(
            (
                edge.dependent.value,
                edge.dependency.ecosystem,
                edge.dependency.name,
            ),
            [],
        ).append(edge)
    return overlay_by_reference


@dataclass(slots=True)
class _GraphBuildState:
    """Mutable working state threaded through dependency-edge resolution.

    This is internal builder scratch space, not a public frozen record; it
    intentionally has no ``__post_init__`` validation of its own.
    """

    project_map: dict[str, ProjectRecord]
    package_map: dict[str, PackageRecord]
    owners: dict[tuple[Ecosystem, str], list[PackageKey]]
    overlay_by_reference: dict[tuple[str, Ecosystem, str], list[DependencyEdge]]
    edges: list[DependencyEdge]
    seen_edges: dict[tuple[str, str], DependencyEdge]
    consumed_overlay_edges: set[DependencyEdge]
    diagnostics: list[Diagnostic]


def _reject_ambiguous_overlay_owner(
    package: PackageRecord,
    target: PackageReference,
    explicit_overlays: tuple[DependencyEdge, ...],
    state: _GraphBuildState,
) -> bool:
    """Verbatim relocation of the ``target.repository_id is None`` guard of
    ``_resolve_dependency_via_overlay``; no side effect, order, or
    condition changed. Returns ``True`` when a diagnostic was raised and
    the caller must stop (equivalent to the original branch's ``return``)."""

    if target.repository_id is not None:
        return False
    overlay_owners = tuple(
        sorted({edge.dependency.value for edge in explicit_overlays})
    )
    if len(overlay_owners) <= 1:
        return False
    state.diagnostics.append(
        Diagnostic(
            GraphDiagnosticCode.AMBIGUOUS_PACKAGE_OWNER,
            f"{package.key.value}->{target.ecosystem.value}:{target.name}",
            "overlay dependency has more than one possible owner",
            tuple(
                (f"owner_{index}", owner) for index, owner in enumerate(overlay_owners)
            ),
        )
    )
    state.consumed_overlay_edges.update(explicit_overlays)
    return True


def _reject_mismatched_overlay_owner(
    package: PackageRecord,
    target: PackageReference,
    explicit_overlays: tuple[DependencyEdge, ...],
    state: _GraphBuildState,
) -> bool:
    """Verbatim relocation of the ``target.repository_id is not None``
    guard of ``_resolve_dependency_via_overlay``; no side effect, order, or
    condition changed. Returns ``True`` when a diagnostic was raised and
    the caller must stop (equivalent to the original branch's ``return``)."""

    if target.repository_id is None:
        return False
    mismatched = tuple(
        edge
        for edge in explicit_overlays
        if edge.dependency.repository_id != target.repository_id
    )
    if not mismatched:
        return False
    state.diagnostics.append(
        Diagnostic(
            GraphDiagnosticCode.INVALID_METADATA,
            f"{package.key.value}->{target.ecosystem.value}:{target.name}",
            "overlay edge owner conflicts with explicit metadata owner",
        )
    )
    return True


def _resolve_dependency_via_overlay(
    package: PackageRecord,
    target: PackageReference,
    explicit_overlays: tuple[DependencyEdge, ...],
    state: _GraphBuildState,
) -> None:
    """Verbatim relocation of the ``if explicit_overlays:`` branch body of
    ``build_dependency_graph``'s per-dependency resolution loop; no side
    effect, order, or condition changed. Every original sub-branch ended in
    ``continue``, so the caller always continues after calling this."""

    if _reject_ambiguous_overlay_owner(package, target, explicit_overlays, state):
        return
    if _reject_mismatched_overlay_owner(package, target, explicit_overlays, state):
        return
    for edge in explicit_overlays:
        _append_edge(edge, state.edges, state.seen_edges, state.diagnostics)
        state.consumed_overlay_edges.add(edge)


def _resolve_dependency_via_owners(
    package: PackageRecord,
    spec: DependencySpec,
    target: PackageReference,
    state: _GraphBuildState,
) -> None:
    """Verbatim relocation of the implicit-owner-resolution branch body of
    ``build_dependency_graph``'s per-dependency resolution loop (the code
    path taken when there is no explicit overlay); no side effect, order,
    or condition changed."""

    candidates = state.owners.get((target.ecosystem, target.name), [])
    if target.repository_id is not None:
        candidate_id = PackageKey(
            target.repository_id, target.ecosystem, target.name
        ).value
        candidate_record = state.package_map.get(candidate_id)
        candidates = [candidate_record.key] if candidate_record else []
        if target.repository_id not in state.project_map:
            state.diagnostics.append(
                Diagnostic(
                    GraphDiagnosticCode.MISSING_PROJECT,
                    target.repository_id,
                    "explicit dependency edge names an unknown project",
                    (("dependent", package.key.repository_id),),
                )
            )
    if not candidates:
        state.diagnostics.append(
            Diagnostic(
                GraphDiagnosticCode.MISSING_PACKAGE,
                f"{package.key.value}->{target.ecosystem.value}:{target.name}",
                "dependency package has no known owner",
            )
        )
        return
    if len(candidates) > 1:
        state.diagnostics.append(
            Diagnostic(
                GraphDiagnosticCode.AMBIGUOUS_PACKAGE_OWNER,
                f"{package.key.value}->{target.ecosystem.value}:{target.name}",
                "dependency package has more than one possible owner; use an explicit repository identity",
                tuple(
                    (f"owner_{index}", item.value)
                    for index, item in enumerate(candidates)
                ),
            )
        )
        return
    edge = DependencyEdge(
        dependent=package.key,
        dependency=candidates[0],
        floor=spec.floor,
        source=spec.source,
        confidence=(
            EdgeConfidence.EXPLICIT
            if target.repository_id is not None
            else EdgeConfidence.INFERRED
        ),
    )
    _append_edge(edge, state.edges, state.seen_edges, state.diagnostics)


def _resolve_package_dependency(
    package: PackageRecord, spec: DependencySpec, state: _GraphBuildState
) -> None:
    """Verbatim relocation of the per-spec dispatch of
    ``build_dependency_graph``'s per-dependency resolution loop; no side
    effect, order, or condition changed."""

    target = spec.target
    explicit_overlays = tuple(
        state.overlay_by_reference.get(
            (package.key.value, target.ecosystem, target.name), []
        )
    )
    if explicit_overlays:
        _resolve_dependency_via_overlay(package, target, explicit_overlays, state)
        return
    _resolve_dependency_via_owners(package, spec, target, state)


def _resolve_all_package_dependencies(state: _GraphBuildState) -> None:
    """Verbatim relocation of ``build_dependency_graph``'s outer
    package/spec iteration; no side effect, order, or condition changed."""

    for package in sorted(state.package_map.values(), key=lambda item: item.key.value):
        for spec in package.dependencies:
            _resolve_package_dependency(package, spec, state)


def _validate_overlay_edge_membership(
    edge: DependencyEdge, state: _GraphBuildState
) -> None:
    """Verbatim relocation of the per-edge membership checks in
    ``build_dependency_graph``'s unconsumed-overlay-edge loop; no side
    effect, order, or condition changed."""

    if edge.dependent.repository_id not in state.project_map:
        state.diagnostics.append(
            Diagnostic(
                GraphDiagnosticCode.MISSING_PROJECT,
                edge.dependent.repository_id,
                "overlay edge dependent project is not selected",
            )
        )
    if edge.dependency.repository_id not in state.project_map:
        state.diagnostics.append(
            Diagnostic(
                GraphDiagnosticCode.MISSING_PROJECT,
                edge.dependency.repository_id,
                "overlay edge dependency project is not selected",
            )
        )
    if edge.dependent.value not in state.package_map:
        state.diagnostics.append(
            Diagnostic(
                GraphDiagnosticCode.MISSING_PACKAGE,
                edge.dependent.value,
                "overlay edge dependent package is not declared",
            )
        )
    if edge.dependency.value not in state.package_map:
        state.diagnostics.append(
            Diagnostic(
                GraphDiagnosticCode.MISSING_PACKAGE,
                edge.dependency.value,
                "overlay edge dependency package is not declared",
            )
        )


def _append_unconsumed_overlay_edges(
    overlay_values: tuple[DependencyEdge, ...], state: _GraphBuildState
) -> None:
    """Verbatim relocation of ``build_dependency_graph``'s final overlay
    pass (append-if-unconsumed plus membership checks); no side effect,
    order, or condition changed."""

    for edge in overlay_values:
        if edge not in state.consumed_overlay_edges:
            _append_edge(edge, state.edges, state.seen_edges, state.diagnostics)
        _validate_overlay_edge_membership(edge, state)


def _assemble_dependency_graph(
    project_map: dict[str, ProjectRecord],
    package_map: dict[str, PackageRecord],
    edges: list[DependencyEdge],
    project_edges: tuple[tuple[str, str], ...],
    groups: tuple[tuple[str, ...], ...],
) -> DependencyGraph:
    """Verbatim relocation of ``build_dependency_graph``'s final ordering,
    digest computation, and ``DependencyGraph`` construction; no side
    effect, order, or condition changed."""

    ordered_projects = tuple(project_map[key] for key in sorted(project_map))
    ordered_packages = tuple(package_map[key] for key in sorted(package_map))
    ordered_edges = tuple(sorted(edges, key=_edge_sort_key))
    payload = {
        "projects": [_project_payload(project) for project in ordered_projects],
        "packages": [_package_payload(package) for package in ordered_packages],
        "edges": [_edge_payload(edge) for edge in ordered_edges],
        "project_edges": project_edges,
        "parallel_groups": groups,
    }
    digest = hashlib.sha256(_canonical_json(payload).encode()).hexdigest()
    return DependencyGraph(
        projects=ordered_projects,
        packages=ordered_packages,
        edges=ordered_edges,
        project_edges=project_edges,
        parallel_groups=groups,
        digest=digest,
    )


def build_dependency_graph(
    projects: Iterable[ProjectRecord],
    *,
    overlay_edges: Iterable[DependencyEdge] = (),
) -> DependencyGraph:
    """Resolve package owners and return a stable project/package DAG.

    All input collections are copied and sorted.  Diagnostics are accumulated
    and raised together, so callers can show every missing or ambiguous edge in
    one refusal before any later mutation path is considered.
    """

    project_values = _normalize_graph_projects(projects)
    overlay_values = _normalize_graph_overlay_edges(overlay_edges)
    project_map, diagnostics = _build_graph_project_map(project_values)
    package_map, owners, package_diagnostics = _build_graph_package_map_and_owners(
        project_map
    )
    diagnostics.extend(package_diagnostics)
    overlay_by_reference = _index_overlay_edges_by_reference(overlay_values)
    state = _GraphBuildState(
        project_map=project_map,
        package_map=package_map,
        owners=owners,
        overlay_by_reference=overlay_by_reference,
        edges=[],
        seen_edges={},
        consumed_overlay_edges=set(),
        diagnostics=diagnostics,
    )
    _resolve_all_package_dependencies(state)
    _append_unconsumed_overlay_edges(overlay_values, state)

    edges = state.edges
    diagnostics = state.diagnostics
    if len(edges) > MAX_EDGES:
        raise WorkspaceReleaseError("workspace dependency edge count exceeds the bound")
    project_edges = tuple(
        sorted(
            {
                (edge.dependent_project_id, edge.dependency_project_id)
                for edge in edges
                if edge.dependent_project_id != edge.dependency_project_id
            }
        )
    )
    groups, cycle_diagnostics = _topological_groups(
        tuple(sorted(project_map)), project_edges
    )
    diagnostics.extend(cycle_diagnostics)
    if diagnostics:
        raise GraphValidationError(_sorted_diagnostics(diagnostics))

    return _assemble_dependency_graph(
        project_map, package_map, edges, project_edges, groups
    )


def _append_edge(
    edge: DependencyEdge,
    edges: list[DependencyEdge],
    seen: dict[tuple[str, str], DependencyEdge],
    diagnostics: list[Diagnostic],
) -> None:
    key = (edge.dependent.value, edge.dependency.value)
    previous = seen.get(key)
    if previous is None:
        seen[key] = edge
        edges.append(edge)
        return
    if previous.floor != edge.floor:
        diagnostics.append(
            Diagnostic(
                GraphDiagnosticCode.CONFLICTING_FLOOR,
                f"{edge.dependent.value}->{edge.dependency.value}",
                "metadata and overlay edges declare different floors",
                (
                    ("first", previous.floor.value if previous.floor else ""),
                    ("second", edge.floor.value if edge.floor else ""),
                ),
            )
        )
    else:
        diagnostics.append(
            Diagnostic(
                GraphDiagnosticCode.DUPLICATE_EDGE,
                f"{edge.dependent.value}->{edge.dependency.value}",
                "dependency edge was declared more than once",
            )
        )


def _build_project_dependency_maps(
    projects: tuple[str, ...], project_edges: tuple[tuple[str, str], ...]
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Verbatim relocation of ``_topological_groups``'s dependency/dependent
    map construction loop; no side effect, order, or condition changed."""

    dependencies: dict[str, set[str]] = {project: set() for project in projects}
    dependents: dict[str, set[str]] = {project: set() for project in projects}
    for dependent, dependency in project_edges:
        if dependent == dependency:
            continue
        if dependent not in dependencies or dependency not in dependencies:
            continue
        dependencies[dependent].add(dependency)
        dependents[dependency].add(dependent)
    return dependencies, dependents


def _cycle_diagnostic(
    remaining: set[str], dependencies: dict[str, set[str]]
) -> Diagnostic:
    """Verbatim relocation of ``_topological_groups``'s cycle-diagnostic
    construction; no side effect, order, or condition changed."""

    cycle = _cycle_path(remaining, dependencies)
    return Diagnostic(
        GraphDiagnosticCode.CYCLE,
        "workspace dependency graph",
        "dependency graph contains a cycle",
        (("path", " -> ".join(cycle)),),
    )


def _advance_topological_frontier(
    ready: tuple[str, ...],
    remaining: set[str],
    dependencies: dict[str, set[str]],
    dependents: dict[str, set[str]],
) -> None:
    """Verbatim relocation of ``_topological_groups``'s frontier-advance
    loop; no side effect, order, or condition changed."""

    for project in ready:
        remaining.remove(project)
        for dependent in dependents[project]:
            dependencies[dependent].discard(project)


def _topological_groups(
    projects: tuple[str, ...], project_edges: tuple[tuple[str, str], ...]
) -> tuple[tuple[tuple[str, ...], ...], tuple[Diagnostic, ...]]:
    dependencies, dependents = _build_project_dependency_maps(projects, project_edges)
    remaining = set(projects)
    groups: list[tuple[str, ...]] = []
    while remaining:
        ready = tuple(
            sorted(project for project in remaining if not dependencies[project])
        )
        if not ready:
            return tuple(groups), (_cycle_diagnostic(remaining, dependencies),)
        groups.append(ready)
        _advance_topological_frontier(ready, remaining, dependencies, dependents)
    return tuple(groups), ()


def _cycle_path(
    remaining: set[str], dependencies: dict[str, set[str]]
) -> tuple[str, ...]:
    """Return one stable cycle path for a deterministic diagnostic."""

    visiting: set[str] = set()
    stack: list[str] = []

    def visit(node: str) -> tuple[str, ...] | None:
        if node in visiting:
            index = stack.index(node)
            return tuple((*stack[index:], node))
        visiting.add(node)
        stack.append(node)
        for dependency in sorted(dependencies[node]):
            if dependency not in remaining:
                continue
            result = visit(dependency)
            if result:
                return result
        stack.pop()
        visiting.remove(node)
        return None

    for node in sorted(remaining):
        result = visit(node)
        if result:
            return result
    return tuple(sorted(remaining))


def _validate_bounded_mapping_key(
    key: object, field_name: str, keys: list[str]
) -> None:
    """Verbatim relocation of the per-key body of ``_bounded_mapping_keys``'s
    iteration loop; no side effect, order, or condition changed."""

    if (
        type(key) is not str
        or not key
        or key.strip() != key
        or len(key) > MAX_STRING_LENGTH
        or any(ord(char) < 0x20 or ord(char) == 0x7F for char in key)
    ):
        raise WorkspaceReleaseError(f"{field_name} keys must be bounded strings")
    if key in keys:
        raise WorkspaceReleaseError(f"{field_name} contains duplicate keys")


def _bounded_mapping_keys(
    value: Mapping[str, object],
    field_name: str,
    allowed: frozenset[str],
) -> tuple[str, ...]:
    """Validate mapping keys without sorting or materializing untrusted input."""

    keys: list[str] = []
    try:
        iterator = iter(value)
        for index, key in enumerate(iterator):
            if index >= len(allowed):
                raise WorkspaceReleaseError(f"{field_name} has too many keys")
            _validate_bounded_mapping_key(key, field_name, keys)
            keys.append(cast(str, key))
    except WorkspaceReleaseError:
        raise
    except Exception:
        raise WorkspaceReleaseError(f"{field_name} keys could not be read") from None
    if any(key not in allowed for key in keys):
        raise WorkspaceReleaseError(f"{field_name} has unsupported fields")
    return tuple(keys)


def _safe_mapping_get(
    value: Mapping[str, object],
    key: str,
    default: object,
    field_name: str,
) -> object:
    """Read one validated mapping value without exposing mapping exceptions."""

    try:
        return value.get(key, default)
    except Exception:
        raise WorkspaceReleaseError(f"{field_name} values could not be read") from None


_LEGACY_PHASE_KEYS = frozenset(
    {
        "name",
        "phase",
        "project",
        "projects",
        "bulk_bump",
        "bulk_push",
        "wait_minutes",
        "updates",
        "exclude",
    }
)


def _legacy_phase_references(
    raw: Mapping[str, object], index: int, total_project_references: int
) -> tuple[list[str], int]:
    """Verbatim relocation of ``phase_manifest_from_mapping``'s per-phase
    project-reference construction and the running-total bound check; no
    side effect, order, or condition changed. Returns
    ``(refs, updated_total_project_references)``."""

    project = _safe_mapping_get(raw, "project", None, f"phase {index}")
    projects = _safe_mapping_get(raw, "projects", (), f"phase {index}")
    refs: list[str] = []
    if project is not None:
        refs.append(_bounded_text(project, f"phase {index} project"))
    if type(projects) not in (list, tuple):
        raise WorkspaceReleaseError(f"phase {index} projects must be a sequence")
    project_values = _bounded_sequence(
        projects,
        f"phase {index} projects",
        max_items=MAX_PROJECTS,
    )
    refs.extend(
        _bounded_text(item, f"phase {index} project") for item in project_values
    )
    if len(refs) > MAX_PROJECTS:
        raise WorkspaceReleaseError(f"phase {index} projects exceed the project bound")
    total_project_references += len(refs)
    if total_project_references > MAX_EDGES:
        raise WorkspaceReleaseError(
            "phase manifest project references exceed the bounded total"
        )
    if len(refs) != len(set(refs)):
        raise WorkspaceReleaseError(f"phase {index} project references must be unique")
    return refs, total_project_references


def _legacy_phase_flags(
    raw: Mapping[str, object], index: int
) -> tuple[int, bool, bool]:
    """Verbatim relocation of ``phase_manifest_from_mapping``'s
    ``wait_minutes``/bulk-flag reads and checks; no side effect, order, or
    condition changed. Returns ``(wait, bulk_bump, bulk_push)``."""

    wait = _safe_mapping_get(raw, "wait_minutes", 0, f"phase {index}")
    if isinstance(wait, bool) or not isinstance(wait, int) or wait < 0:
        raise WorkspaceReleaseError(f"phase {index} wait_minutes must be non-negative")
    bulk_bump = _safe_mapping_get(raw, "bulk_bump", False, f"phase {index}")
    bulk_push = _safe_mapping_get(raw, "bulk_push", False, f"phase {index}")
    if not isinstance(bulk_bump, bool) or not isinstance(bulk_push, bool):
        raise WorkspaceReleaseError(f"phase {index} bulk flags must be booleans")
    return cast(int, wait), cast(bool, bulk_bump), cast(bool, bulk_push)


def _legacy_phase_from_mapping(
    raw: object, index: int, total_project_references: int
) -> tuple[LegacyPhase, int]:
    """Verbatim relocation of the per-item body of
    ``phase_manifest_from_mapping``'s phase-construction loop; no side
    effect, order, or condition changed. Returns
    ``(phase, updated_total_project_references)``."""

    if not isinstance(raw, Mapping):
        raise WorkspaceReleaseError(f"phase {index} must be a mapping")
    _bounded_mapping_keys(raw, f"phase {index}", _LEGACY_PHASE_KEYS)
    name = _bounded_text(
        _safe_mapping_get(raw, "name", f"phase-{index + 1}", f"phase {index}"),
        "phase name",
    )
    phase = _safe_mapping_get(raw, "phase", index + 1, f"phase {index}")
    if isinstance(phase, bool) or not isinstance(phase, int) or phase < 1:
        raise WorkspaceReleaseError(f"phase {index} number must be positive")
    refs, total_project_references = _legacy_phase_references(
        raw, index, total_project_references
    )
    wait, bulk_bump, bulk_push = _legacy_phase_flags(raw, index)
    phase_record = LegacyPhase(
        name=name,
        phase=phase,
        project_references=tuple(refs),
        bulk_bump=bulk_bump,
        bulk_push=bulk_push,
        wait_minutes=wait,
    )
    return phase_record, total_project_references


def phase_manifest_from_mapping(value: Mapping[str, object]) -> LegacyPhaseManifest:
    """Copy the current phase manifest into an immutable compatibility view.

    This function accepts the historical ``maintenance`` mapping only as
    read-only input.  It intentionally preserves bare project references for
    the later shadow comparator; those strings are never used as graph keys.
    """

    if not isinstance(value, Mapping):
        raise WorkspaceReleaseError("phase manifest keys must be strings")
    allowed = frozenset({"description", "phases"})
    _bounded_mapping_keys(value, "phase manifest", allowed)
    phases_value = _safe_mapping_get(value, "phases", (), "phase manifest")
    if type(phases_value) not in (list, tuple):
        raise WorkspaceReleaseError("phase manifest phases must be a sequence")
    phase_values = _bounded_sequence(
        phases_value,
        "phase manifest phases",
        max_items=MAX_PLAN_STAGES,
    )
    phases: list[LegacyPhase] = []
    total_project_references = 0
    for index, raw in enumerate(phase_values):
        phase_record, total_project_references = _legacy_phase_from_mapping(
            raw, index, total_project_references
        )
        phases.append(phase_record)
    return LegacyPhaseManifest(
        phases=tuple(sorted(phases, key=lambda item: (item.phase, item.name)))
    )


# Compact aliases make the pure seam discoverable without exposing an executor.
build_graph = build_dependency_graph
read_phase_manifest = phase_manifest_from_mapping


class FleetEvidenceKind(StrEnum):
    """Non-package sources that can affect a fleet release order."""

    DYNAMIC = "dynamic"
    RESOLVER = "resolver"
    DEPLOYMENT = "deployment"
    FRONTEND = "frontend"


@dataclass(frozen=True, slots=True)
class FleetSCC:
    """Exact member and internal-edge record for one cyclic component."""

    members: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]
    digest: str


class FleetCycleError(WorkspaceReleaseError):
    """Release refusal carrying every nontrivial fleet SCC."""

    def __init__(self, components: tuple[FleetSCC, ...]) -> None:
        self.components = components
        super().__init__(f"fleet order has {len(components)} cyclic components")


def _fleet_scc_nodes(project_ids: Iterable[str]) -> tuple[str, ...]:
    raw_nodes = _bounded_sequence(project_ids, "fleet projects", max_items=MAX_PROJECTS)
    if any(
        type(node) is not str or canonical_repository_id(node) != node
        for node in raw_nodes
    ):
        raise WorkspaceReleaseError("fleet SCC projects must have canonical IDs")
    nodes = tuple(sorted(cast(tuple[str, ...], raw_nodes)))
    if len(nodes) != len(set(nodes)):
        raise WorkspaceReleaseError("fleet SCC project IDs are duplicated")
    return nodes


def _fleet_scc_edges(
    project_edges: Iterable[tuple[str, str]], nodes: tuple[str, ...]
) -> tuple[tuple[tuple[str, str], ...], dict[str, set[str]], dict[str, set[str]]]:
    raw_edges = _bounded_sequence(
        project_edges, "fleet project edges", max_items=MAX_EDGES
    )
    edges: list[tuple[str, str]] = []
    adjacent: dict[str, set[str]] = {node: set() for node in nodes}
    reverse: dict[str, set[str]] = {node: set() for node in nodes}
    for pair in raw_edges:
        dependent, dependency = _validated_fleet_scc_edge(pair, adjacent)
        edges.append((dependent, dependency))
        adjacent[dependent].add(dependency)
        reverse[dependency].add(dependent)
    if len(edges) != len(set(edges)):
        raise WorkspaceReleaseError("fleet SCC edges are duplicated")
    return tuple(edges), adjacent, reverse


def _validated_fleet_scc_edge(
    pair: object, adjacent: Mapping[str, set[str]]
) -> tuple[str, str]:
    if type(pair) is not tuple or len(pair) != 2:
        raise WorkspaceReleaseError("fleet SCC edge is invalid")
    dependent, dependency = pair
    if type(dependent) is not str or type(dependency) is not str:
        raise WorkspaceReleaseError("fleet SCC edge endpoints must be strings")
    if dependent not in adjacent or dependency not in adjacent:
        raise WorkspaceReleaseError("fleet SCC edge has unknown endpoint")
    return dependent, dependency


def _fleet_scc_finish_order(
    nodes: tuple[str, ...], adjacent: Mapping[str, set[str]]
) -> list[str]:
    seen: set[str] = set()
    finish: list[str] = []
    for root in nodes:
        if root in seen:
            continue
        seen.add(root)
        stack = [(root, iter(sorted(adjacent[root])))]
        while stack:
            node, neighbors = stack[-1]
            next_node = next(neighbors, None)
            if next_node is None:
                finish.append(node)
                stack.pop()
            elif next_node not in seen:
                seen.add(next_node)
                stack.append((next_node, iter(sorted(adjacent[next_node]))))
    return finish


def _fleet_scc_members(
    root: str, reverse: Mapping[str, set[str]], seen: set[str]
) -> set[str]:
    members: set[str] = set()
    frontier = [root]
    seen.add(root)
    while frontier:
        node = frontier.pop()
        members.add(node)
        for next_node in reverse[node]:
            if next_node not in seen:
                seen.add(next_node)
                frontier.append(next_node)
    return members


def _fleet_scc_record(
    members: set[str], edges: tuple[tuple[str, str], ...]
) -> FleetSCC:
    exact_members = tuple(sorted(members))
    exact_edges = tuple(
        sorted(pair for pair in edges if pair[0] in members and pair[1] in members)
    )
    payload = {"members": exact_members, "edges": exact_edges}
    return FleetSCC(
        exact_members,
        exact_edges,
        hashlib.sha256(_canonical_json(payload).encode()).hexdigest(),
    )


def find_fleet_sccs(
    project_ids: Iterable[str], project_edges: Iterable[tuple[str, str]]
) -> tuple[FleetSCC, ...]:
    """Return all exact cyclic SCCs with bounded, iterative traversal."""

    nodes = _fleet_scc_nodes(project_ids)
    edges, adjacent, reverse = _fleet_scc_edges(project_edges, nodes)
    finish = _fleet_scc_finish_order(nodes, adjacent)
    seen: set[str] = set()
    components: list[FleetSCC] = []
    for root in reversed(finish):
        if root in seen:
            continue
        members = _fleet_scc_members(root, reverse, seen)
        if len(members) == 1 and (root, root) not in edges:
            continue
        components.append(_fleet_scc_record(members, edges))
    return tuple(sorted(components, key=lambda component: component.members))


@dataclass(frozen=True, order=True, slots=True)
class FleetEdgeObservation:
    """One resolved, source-attributed consumer-to-provider relationship."""

    kind: FleetEvidenceKind
    dependent: str
    dependency: str
    source_digest: str

    def __post_init__(self) -> None:
        if type(self.kind) is not FleetEvidenceKind:
            raise WorkspaceReleaseError("fleet evidence kind is unsupported")
        dependent = canonical_repository_id(self.dependent)
        dependency = canonical_repository_id(self.dependency)
        if dependent == dependency:
            raise WorkspaceReleaseError("fleet observation cannot be a self-edge")
        digest = _bounded_text(self.source_digest, "fleet source digest", max_length=64)
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise WorkspaceReleaseError("fleet source digest must be SHA-256")
        object.__setattr__(self, "dependent", dependent)
        object.__setattr__(self, "dependency", dependency)


@dataclass(frozen=True, slots=True)
class FleetOrderReceipt:
    """Immutable preflight identity; scanners must supply source coverage receipts."""

    manifest_digest: str
    graph_digest: str
    project_ids: tuple[str, ...]
    observations: tuple[FleetEdgeObservation, ...]
    coverage_receipts: tuple[tuple[FleetEvidenceKind, str], ...]
    project_edges: tuple[tuple[str, str], ...]
    parallel_groups: tuple[tuple[str, ...], ...]
    digest: str

    def canonical_payload(self) -> dict[str, object]:
        return {
            "manifest_digest": self.manifest_digest,
            "graph_digest": self.graph_digest,
            "project_ids": self.project_ids,
            "observations": tuple(
                (row.kind.value, row.dependent, row.dependency, row.source_digest)
                for row in self.observations
            ),
            "coverage_receipts": tuple(
                (kind.value, digest) for kind, digest in self.coverage_receipts
            ),
            "project_edges": self.project_edges,
            "parallel_groups": self.parallel_groups,
        }


def _fleet_coverage(
    manifest_digest: str, coverage_receipts: Mapping[FleetEvidenceKind, str]
) -> tuple[tuple[FleetEvidenceKind, str], ...]:
    if not _fleet_digest_valid(manifest_digest):
        raise WorkspaceReleaseError("fleet manifest digest must be SHA-256")
    if (
        type(coverage_receipts) is not dict
        or any(type(kind) is not FleetEvidenceKind for kind in coverage_receipts)
        or set(coverage_receipts) != set(FleetEvidenceKind)
    ):
        raise WorkspaceReleaseError("fleet coverage requires all four source receipts")
    coverage = tuple(sorted(coverage_receipts.items(), key=lambda item: item[0].value))
    if any(
        type(kind) is not FleetEvidenceKind or not _fleet_digest_valid(digest)
        for kind, digest in coverage
    ):
        raise WorkspaceReleaseError("fleet coverage receipt digest is invalid")
    return coverage


def _fleet_digest_valid(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _fleet_observations(
    observations: Iterable[FleetEdgeObservation], projects: tuple[str, ...]
) -> tuple[FleetEdgeObservation, ...]:
    rows = _typed_sequence(
        observations, "fleet observations", FleetEdgeObservation, max_items=MAX_EDGES
    )
    rows = tuple(sorted(rows))
    if len(rows) != len(set(rows)):
        raise WorkspaceReleaseError("fleet observation is duplicated")
    known = set(projects)
    if any(row.dependent not in known or row.dependency not in known for row in rows):
        raise WorkspaceReleaseError(
            "fleet observation has an unknown repository endpoint"
        )
    return rows


def _fleet_order_geometry(
    graph: DependencyGraph,
    projects: tuple[str, ...],
    rows: tuple[FleetEdgeObservation, ...],
) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, ...], ...]]:
    edges = tuple(
        sorted(
            set(graph.project_edges) | {(row.dependent, row.dependency) for row in rows}
        )
    )
    components = find_fleet_sccs(projects, edges)
    if components:
        raise FleetCycleError(components)
    groups, diagnostics = _topological_groups(projects, edges)
    if diagnostics:
        raise GraphValidationError(diagnostics)
    return edges, groups


def build_fleet_order_receipt(
    graph: DependencyGraph,
    *,
    manifest_digest: str,
    observations: Iterable[FleetEdgeObservation],
    coverage_receipts: Mapping[FleetEvidenceKind, str],
) -> FleetOrderReceipt:
    """Bind four explicit source scans and all observed edges to one DAG.

    A zero-edge partition still needs its scanner receipt. This pure preflight
    cannot prove a scanner was complete; its producer and live consumers are
    separate release gates.
    """

    if type(graph) is not DependencyGraph:
        raise WorkspaceReleaseError("fleet order requires a dependency graph")
    coverage = _fleet_coverage(manifest_digest, coverage_receipts)
    projects = tuple(project.project_id for project in graph.projects)
    rows = _fleet_observations(observations, projects)
    edges, groups = _fleet_order_geometry(graph, projects, rows)
    receipt = FleetOrderReceipt(
        manifest_digest=manifest_digest,
        graph_digest=graph.digest,
        project_ids=projects,
        observations=rows,
        coverage_receipts=coverage,
        project_edges=edges,
        parallel_groups=groups,
        digest="",
    )
    return replace(
        receipt,
        digest=hashlib.sha256(
            _canonical_json(receipt.canonical_payload()).encode()
        ).hexdigest(),
    )


def validate_fleet_order_receipt(
    graph: DependencyGraph, receipt: FleetOrderReceipt
) -> None:
    """Rebuild every order field, so a rehashed forged receipt is refused."""

    if type(receipt) is not FleetOrderReceipt:
        raise WorkspaceReleaseError("fleet order receipt type is unsupported")
    if receipt.graph_digest != graph.digest:
        raise WorkspaceReleaseError("fleet order graph digest does not match source")
    expected = build_fleet_order_receipt(
        graph,
        manifest_digest=receipt.manifest_digest,
        observations=receipt.observations,
        coverage_receipts=dict(receipt.coverage_receipts),
    )
    if receipt != expected:
        raise WorkspaceReleaseError("fleet order receipt does not match source")


__all__ = [
    "C11_CONTRACT_VERSION",
    "DependencyEdge",
    "DependencyGraph",
    "DependencySpec",
    "Diagnostic",
    "EdgeConfidence",
    "Ecosystem",
    "FloorRewrite",
    "FleetEdgeObservation",
    "FleetEvidenceKind",
    "FleetCycleError",
    "FleetOrderReceipt",
    "FleetSCC",
    "GraphDiagnosticCode",
    "GraphValidationError",
    "LegacyPhase",
    "LegacyPhaseManifest",
    "PackageKey",
    "PackageRecord",
    "PackageReference",
    "PlanStage",
    "ProjectRecord",
    "ReleaseStage",
    "Version",
    "VersionFloor",
    "VersionSource",
    "WorkspaceReleaseError",
    "WorkspaceReleasePlan",
    "build_dependency_graph",
    "build_fleet_order_receipt",
    "build_graph",
    "find_fleet_sccs",
    "validate_fleet_order_receipt",
    "canonical_repository_id",
    "phase_manifest_from_mapping",
    "plan_digest",
    "read_phase_manifest",
    "resolve_version_sources",
]
