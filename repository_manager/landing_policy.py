"""Pure RMDD-13 certified landing policy.

This module is deliberately a value-only boundary.  It verifies the immutable
generation and certificate against one caller-supplied observation of the
repository, canonical checkout, and target branch.  It does not open Git,
acquire a lease, inspect a worktree, move a ref, or write an event.  A later
landing controller owns those effects and must take a fresh observation while
holding the repository-manager canonical lease before it performs the update.

The refusal values are wire-level strings.  They are intentionally more
specific than the broad repository-development failure classes because a
landing caller needs an actionable answer without parsing free-form text.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum, StrEnum
from typing import Any, TypeVar, cast

from pydantic import BaseModel
from pydantic_core import PydanticSerializationError

from repository_manager.development import (
    CONTRACT_VERSION,
    ArtifactReference,
    CandidateVersion,
    Generation,
    GenerationState,
    LandingOutcome,
    RepositoryIdentity,
    TargetKind,
    TargetPolicy,
    ValidationStage,
)
from repository_manager.development.serialization import canonical_json
from repository_manager.validation_evidence import (
    EvidenceOutcome,
    GateEvidence,
    ValidationCertificate,
    ValidationFailureClass,
    verify_certificate,
)

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_REF_FORBIDDEN_RE = re.compile(r"[\x00-\x20~^:?*\\\[]")
_MAX_DETAIL_BYTES = 4096
_MAX_TARGET_HOLDERS = 1024
_MAX_EVIDENCE_ITEMS = 256
_MAX_EVIDENCE_SEQUENCE_ITEMS = 256
_MAX_EVIDENCE_FIELD_BYTES = 1024
_MAX_EVIDENCE_TOTAL_BYTES = 4 * 1024 * 1024
_MAX_FENCE_BYTES = 256
_MAX_MAPPING_KEYS = 64
_MAX_AUTHORITY_BYTES = 1024 * 1024
_UNSAFE_UNICODE_CATEGORIES = frozenset({"Cc", "Cf", "Co", "Cs", "Zl", "Zp"})
_BIDI_CONTROLS = frozenset(
    {
        "\u061c",
        "\u200e",
        "\u200f",
        "\u202a",
        "\u202b",
        "\u202c",
        "\u202d",
        "\u202e",
        "\u2066",
        "\u2067",
        "\u2068",
        "\u2069",
    }
)

_REPOSITORY_FIELDS = (
    "contract_version",
    "repository_id",
    "canonical_path",
    "configured_roots",
    "origin",
)
_TARGET_FIELDS = (
    "contract_version",
    "kind",
    "alias",
    "capability_labels",
)
_CANDIDATE_FIELDS = ("contract_version", "candidate_id", "version", "candidate_sha")
_GENERATION_FIELDS = (
    "contract_version",
    "generation_id",
    "repository",
    "target_branch",
    "target",
    "base_sha",
    "expected_landing_base_sha",
    "candidate_versions",
    "config_digest",
    "toolchain_digest",
    "state",
    "sealed_at",
    "synthetic_commit_sha",
    "tree_sha",
    "validation_evidence_ids",
    "build_artifact_refs",
    "bisection_lineage",
    "landing_fence",
    "landing_result",
    "reason",
)

_EnumT = TypeVar("_EnumT", bound=StrEnum)


class LandingPolicyError(ValueError):
    """A landing-policy input is not one of the closed typed values."""


# These are malformed-input/validation failures only.  In particular,
# RuntimeError and other programmer/system failures must cross trusted
# computation seams instead of being converted into a refusal.
_MALFORMED_INPUT_ERRORS: tuple[type[Exception], ...] = (
    LandingPolicyError,
    ValueError,
    TypeError,
    AttributeError,
    KeyError,
    IndexError,
    PydanticSerializationError,
)


class LandingRefusalCode(StrEnum):
    """Stable, actionable refusal values for the certified landing seam."""

    REQUEST_INVALID = "request_invalid"
    GENERATION_REQUIRED = "generation_required"
    GENERATION_INVALID = "generation_invalid"
    GENERATION_ID_MISMATCH = "generation_id_mismatch"
    GENERATION_ANCHOR_REQUIRED = "generation_anchor_required"
    GENERATION_ANCHOR_MISMATCH = "generation_anchor_mismatch"
    CERTIFICATE_REQUIRED = "certificate_required"
    CERTIFICATE_ANCHOR_REQUIRED = "certificate_anchor_required"
    CERTIFICATE_ANCHOR_MISMATCH = "certificate_anchor_mismatch"
    CERTIFICATE_INVALID = "certificate_invalid"
    EVIDENCE_INVALID = "evidence_invalid"
    CERTIFICATE_GENERATION_MISMATCH = "certificate_generation_mismatch"
    CERTIFICATE_TREE_MISMATCH = "certificate_tree_mismatch"
    CERTIFICATE_INPUT_MISMATCH = "certificate_input_mismatch"
    GENERATION_NOT_CERTIFIED = "generation_not_certified"
    GENERATION_INCOMPLETE = "generation_incomplete"
    REPOSITORY_MISMATCH = "repository_mismatch"
    TARGET_MISMATCH = "target_mismatch"
    EXPECTED_BASE_MISMATCH = "expected_base_mismatch"
    TARGET_MOVED = "target_moved"
    FENCE_REQUIRED = "fence_required"
    STALE_FENCE = "stale_fence"
    CANONICAL_LEASE_REQUIRED = "canonical_lease_required"
    CANONICAL_DIRTY = "canonical_dirty"
    TARGET_OCCUPIED = "target_occupied"


def _require_bool(value: object, field_name: str) -> bool:
    if type(value) is not bool:  # bool is intentionally strict at this boundary.
        raise LandingPolicyError(f"{field_name} must be a boolean")
    return value


def _require_sha(value: object, field_name: str) -> str:
    if type(value) is not str or _SHA_RE.fullmatch(value) is None:
        raise LandingPolicyError(
            f"{field_name} must be a 40-character lowercase Git SHA"
        )
    return value


def _require_digest(value: object, field_name: str) -> str:
    if type(value) is not str or _DIGEST_RE.fullmatch(value) is None:
        raise LandingPolicyError(
            f"{field_name} must be a 64-character lowercase digest"
        )
    return value


def _require_bounded_text(
    value: object,
    field_name: str,
    *,
    maximum_bytes: int = _MAX_EVIDENCE_FIELD_BYTES,
    allow_empty: bool = False,
) -> str:
    if type(value) is not str:
        raise LandingPolicyError(f"{field_name} must be a non-blank string")
    if not allow_empty and not value:
        raise LandingPolicyError(f"{field_name} must be a non-blank string")
    if value.strip() != value:
        raise LandingPolicyError(f"{field_name} must not have surrounding whitespace")
    if any(
        unicodedata.category(char) in _UNSAFE_UNICODE_CATEGORIES
        or char in _BIDI_CONTROLS
        for char in value
    ):
        raise LandingPolicyError(f"{field_name} contains unsafe Unicode characters")
    try:
        encoded = value.encode("utf-8")
    except UnicodeError as exc:
        raise LandingPolicyError(f"{field_name} contains invalid Unicode") from exc
    if len(encoded) > maximum_bytes:
        raise LandingPolicyError(f"{field_name} exceeds its bounded size")
    return value


def _ref_has_forbidden_pattern(value: str) -> bool:
    return bool(
        _REF_FORBIDDEN_RE.search(value)
        or value.startswith("-")
        or value.endswith(".")
        or value.endswith(".lock")
        or ".." in value
        or "@{" in value
        or "//" in value
    )


def _ref_is_reserved_name(value: str) -> bool:
    return value in {".", "..", "HEAD"} or _SHA_RE.fullmatch(value) is not None


def _require_ref(value: object, field_name: str) -> str:
    value = _require_bounded_text(value, field_name)
    if not value or value.strip() != value:
        raise LandingPolicyError(f"{field_name} must be a non-blank Git ref")
    if _ref_has_forbidden_pattern(value) or _ref_is_reserved_name(value):
        raise LandingPolicyError(f"{field_name} is not a stable named Git ref")
    return value


def _require_optional_fence(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    return _require_bounded_text(value, field_name, maximum_bytes=_MAX_FENCE_BYTES)


def _require_datetime(value: object, field_name: str) -> datetime:
    if type(value) is not datetime:
        raise LandingPolicyError(f"{field_name} is not a timestamp")
    return value


def _require_optional_datetime(value: object, field_name: str) -> datetime | None:
    if value is None:
        return None
    return _require_datetime(value, field_name)


def _require_optional_int(value: object, field_name: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int:
        raise LandingPolicyError(f"{field_name} must be an integer or None")
    return value


def _bounded_detail(value: str) -> str:
    if type(value) is not str:
        raise LandingPolicyError("landing detail must be a string")
    try:
        normalized = unicodedata.normalize("NFC", value)
    except (TypeError, ValueError):
        normalized = ""
    safe = "".join(
        "?"
        if unicodedata.category(char) in _UNSAFE_UNICODE_CATEGORIES
        or char in _BIDI_CONTROLS
        else char
        for char in normalized
    )
    encoded = safe.encode("utf-8", errors="replace")
    if len(encoded) <= _MAX_DETAIL_BYTES:
        return safe
    # Refusal details may contain candidate-controlled gate names.  A detail
    # overflow must remain a typed refusal, never turn verification into an
    # exception.  Decode after truncation so a partial UTF-8 code point cannot
    # escape the bound.
    return encoded[:_MAX_DETAIL_BYTES].decode("utf-8", errors="ignore")


def _validate_plain_mapping(mapping: dict[object, object], depth: int) -> None:
    if len(mapping) > _MAX_MAPPING_KEYS:
        raise LandingPolicyError("authority mapping exceeds its bounded count")
    for key, item in mapping.items():
        if type(key) is not str:
            raise LandingPolicyError("authority mapping keys must be strings")
        _require_bounded_text(key, "authority mapping key")
        _validate_plain_tree(item, depth=depth + 1)


def _validate_plain_sequence(
    sequence: list[object] | tuple[object, ...], depth: int
) -> None:
    if len(sequence) > _MAX_EVIDENCE_ITEMS:
        raise LandingPolicyError("authority sequence exceeds its bounded count")
    for item in sequence:
        _validate_plain_tree(item, depth=depth + 1)


def _validate_plain_scalar(value: object) -> None:
    if type(value) is str:
        _require_bounded_text(
            value,
            "authority text",
            maximum_bytes=_MAX_AUTHORITY_BYTES,
            allow_empty=True,
        )


def _validate_plain_tree(value: object, *, depth: int = 0) -> None:
    """Reject non-plain or unbounded values before any model validation."""

    if depth > 8:
        raise LandingPolicyError("authority nesting exceeds its bounded depth")
    if type(value) is dict:
        _validate_plain_mapping(cast(dict[object, object], value), depth)
        return
    if type(value) is list:
        _validate_plain_sequence(cast(list[object], value), depth)
        return
    if type(value) is tuple:
        _validate_plain_sequence(cast("tuple[object, ...]", value), depth)
        return
    if value is None or type(value) in {bool, int, float, str}:
        _validate_plain_scalar(value)
        return
    if type(value) is datetime or isinstance(value, Enum):
        return
    raise LandingPolicyError("authority contains a non-plain value")


def _require_contract_version(value: object, field_name: str) -> str:
    version = _require_bounded_text(value, field_name, allow_empty=True)
    if version != CONTRACT_VERSION:
        raise LandingPolicyError(f"{field_name} is not the supported contract version")
    return version


def _require_optional_text(
    value: object,
    field_name: str,
    *,
    maximum_bytes: int = _MAX_EVIDENCE_FIELD_BYTES,
) -> str | None:
    if value is None:
        return None
    return _require_bounded_text(
        value,
        field_name,
        maximum_bytes=maximum_bytes,
    )


def _require_exact_field_keys(
    mapping: object,
    expected_fields: set[str],
    field_name: str,
) -> None:
    """Check field names before comparing or indexing an untrusted mapping."""

    if type(mapping) is dict:
        keys = tuple(cast(dict[object, object], mapping))
    elif type(mapping) is set:
        keys = tuple(cast(set[object], mapping))
    else:
        raise LandingPolicyError(f"{field_name} fields are unavailable")
    if any(type(key) is not str for key in keys):
        raise LandingPolicyError(f"{field_name} fields are unavailable")
    if set(keys) != expected_fields:
        raise LandingPolicyError(f"{field_name} fields are incomplete")


def _plain_model_mapping(value: object, field_name: str) -> dict[str, object]:
    """Take a bounded plain-Python snapshot of a Pydantic authority model."""

    if not isinstance(value, BaseModel):
        raise LandingPolicyError(f"{field_name} is not a typed authority model")
    try:
        state = object.__getattribute__(value, "__dict__")
        fields_set = object.__getattribute__(value, "__pydantic_fields_set__")
        model_fields = type(value).model_fields
        if (
            type(state) is not dict
            or type(fields_set) is not set
            or type(model_fields) is not dict
        ):
            raise LandingPolicyError(f"{field_name} fields are unavailable")
        expected_fields = set(model_fields)
        _require_exact_field_keys(state, expected_fields, field_name)
        _require_exact_field_keys(fields_set, expected_fields, field_name)
        # ``warnings=False`` is deliberate: callers must receive a typed
        # refusal from the shape checks below, never a disposition that depends
        # on Pydantic's serializer warning policy.
        raw = BaseModel.model_dump(
            value, mode="python", exclude_none=False, warnings=False
        )
        if type(raw) is not dict:
            raise LandingPolicyError(f"{field_name} did not produce a mapping")
        _validate_plain_tree(raw)
    except LandingPolicyError:
        raise
    except _MALFORMED_INPUT_ERRORS as exc:
        raise LandingPolicyError(f"{field_name} could not be serialized") from exc
    return dict(raw)


def _plain_payload_mapping(value: object, field_name: str) -> dict[str, object]:
    """Take a bounded mapping from a legacy dataclass canonical payload."""

    # Do not call ``dict(value)`` on an arbitrary Mapping: a hostile Mapping
    # may be infinite or perform effects while iterating.  The exact builtin
    # type is bounded before its shallow snapshot is materialized.
    if type(value) is not dict:
        raise LandingPolicyError(f"{field_name} did not produce a mapping")
    try:
        plain_value = cast(dict[str, object], value)
        if len(plain_value) > _MAX_MAPPING_KEYS:
            raise LandingPolicyError("authority mapping exceeds its bounded count")
        raw = dict(plain_value)
        _validate_plain_tree(raw)
    except LandingPolicyError:
        raise
    except _MALFORMED_INPUT_ERRORS as exc:
        raise LandingPolicyError(f"{field_name} is not a plain mapping") from exc
    return raw


def _require_sequence(
    value: object, field_name: str, *, maximum: int = _MAX_EVIDENCE_ITEMS
) -> tuple[object, ...]:
    if type(value) is list:
        list_value = cast(list[object], value)
        if len(list_value) > maximum:
            raise LandingPolicyError(f"{field_name} exceeds the bounded count")
        return tuple(list_value)
    if type(value) is tuple:
        tuple_value = cast(tuple[object, ...], value)
        if len(tuple_value) > maximum:
            raise LandingPolicyError(f"{field_name} exceeds the bounded count")
        return tuple(tuple_value)
    raise LandingPolicyError(f"{field_name} must be a bounded list or tuple")


def _require_text_sequence(
    value: object,
    field_name: str,
    *,
    maximum: int = _MAX_EVIDENCE_ITEMS,
    maximum_bytes: int = _MAX_EVIDENCE_FIELD_BYTES,
) -> tuple[str, ...]:
    values = _require_sequence(value, field_name, maximum=maximum)
    return tuple(
        _require_bounded_text(item, f"{field_name} entry", maximum_bytes=maximum_bytes)
        for item in values
    )


def _enum_value(value: object, enum_type: type[_EnumT], field_name: str) -> _EnumT:
    if type(value) is enum_type:
        return value
    raise LandingPolicyError(f"{field_name} is not a valid enum value")


def _model_field_values(
    value: BaseModel, field_names: tuple[str, ...], field_name: str
) -> dict[str, object]:
    """Read a complete, explicitly supplied model state.

    Pydantic's ``model_construct`` materializes default values in ``__dict__``
    even when the caller did not supply those fields.  The internal fields-set
    provenance is therefore part of this authority boundary: a model is only
    trusted when every declared field is both present and explicitly supplied.
    """

    try:
        state = object.__getattribute__(value, "__dict__")
        fields_set = object.__getattribute__(value, "__pydantic_fields_set__")
    except AttributeError as exc:
        raise LandingPolicyError(f"{field_name} fields are unavailable") from exc
    expected_fields = set(field_names)
    if type(state) is not dict or type(fields_set) is not set:
        raise LandingPolicyError(f"{field_name} fields are unavailable")
    _require_exact_field_keys(state, expected_fields, field_name)
    _require_exact_field_keys(fields_set, expected_fields, field_name)
    return {name: state[name] for name in field_names}


def _validate_repository_fields(
    fields: dict[str, object], field_name: str = "repository"
) -> None:
    _require_contract_version(
        fields["contract_version"], f"{field_name} contract_version"
    )
    _require_bounded_text(fields["repository_id"], f"{field_name}_id")
    _require_bounded_text(
        fields["canonical_path"],
        f"{field_name} canonical_path",
        maximum_bytes=4096,
    )
    _require_text_sequence(
        fields["configured_roots"],
        "configured roots",
        maximum_bytes=4096,
    )
    _require_optional_text(
        fields["origin"],
        f"{field_name} origin",
        maximum_bytes=4096,
    )


def _validate_target_fields(
    fields: dict[str, object], field_name: str = "target"
) -> None:
    _require_contract_version(
        fields["contract_version"], f"{field_name} contract_version"
    )
    if type(fields["kind"]) is not TargetKind:
        raise LandingPolicyError(f"{field_name} kind is invalid")
    _require_optional_text(fields["alias"], f"{field_name} alias")
    _require_text_sequence(fields["capability_labels"], "target capabilities")


def _validate_candidate_fields(
    fields: dict[str, object], field_name: str = "candidate version"
) -> None:
    _require_contract_version(
        fields["contract_version"], f"{field_name} contract_version"
    )
    _require_bounded_text(fields["candidate_id"], "candidate_id")
    if type(fields["version"]) is not int:
        raise LandingPolicyError("candidate version number is invalid")
    _require_sha(fields["candidate_sha"], "candidate_sha")


def _rebuild_repository(value: object) -> RepositoryIdentity:
    if type(value) is not RepositoryIdentity:
        raise LandingPolicyError("repository is not a typed authority model")
    fields = _model_field_values(value, _REPOSITORY_FIELDS, "repository")
    _validate_repository_fields(fields)
    raw = _plain_model_mapping(value, "repository")
    raw["configured_roots"] = _require_text_sequence(
        raw["configured_roots"],
        "configured roots",
        maximum_bytes=4096,
    )
    try:
        repository = RepositoryIdentity.model_validate(raw, strict=True)
    except _MALFORMED_INPUT_ERRORS as exc:
        raise LandingPolicyError("repository authority is invalid") from exc
    repository_fields = _model_field_values(
        repository, _REPOSITORY_FIELDS, "repository"
    )
    _validate_repository_fields(repository_fields)
    return repository


def _rebuild_target(value: object) -> TargetPolicy:
    if type(value) is not TargetPolicy:
        raise LandingPolicyError("target is not a typed authority model")
    fields = _model_field_values(value, _TARGET_FIELDS, "target")
    _validate_target_fields(fields)
    raw = _plain_model_mapping(value, "target")
    raw["capability_labels"] = _require_text_sequence(
        raw["capability_labels"], "target capabilities"
    )
    try:
        target = TargetPolicy.model_validate(raw, strict=True)
    except _MALFORMED_INPUT_ERRORS as exc:
        raise LandingPolicyError("target authority is invalid") from exc
    target_fields = _model_field_values(target, _TARGET_FIELDS, "target")
    _validate_target_fields(target_fields)
    return target


def _rebuild_candidate(value: object) -> CandidateVersion:
    if type(value) is CandidateVersion:
        _model_field_values(value, _CANDIDATE_FIELDS, "candidate version")
        raw = _plain_model_mapping(value, "candidate version")
    elif type(value) is dict:
        raw = _plain_payload_mapping(value, "candidate version")
        _require_exact_field_keys(raw, set(_CANDIDATE_FIELDS), "candidate version")
    else:
        raise LandingPolicyError("candidate version is not a typed authority model")
    _validate_candidate_fields(raw)
    try:
        candidate = CandidateVersion.model_validate(raw, strict=True)
    except _MALFORMED_INPUT_ERRORS as exc:
        raise LandingPolicyError("candidate version authority is invalid") from exc
    candidate_fields = _model_field_values(
        candidate, _CANDIDATE_FIELDS, "candidate version"
    )
    _validate_candidate_fields(candidate_fields)
    return candidate


def _validate_generation_identity_fields(
    fields: dict[str, object], repository: object, target: object
) -> None:
    if type(repository) is not RepositoryIdentity:
        raise LandingPolicyError("generation repository is not a typed authority model")
    if type(target) is not TargetPolicy:
        raise LandingPolicyError("generation target is not a typed authority model")
    _require_contract_version(fields["contract_version"], "generation contract_version")
    _require_bounded_text(fields["generation_id"], "generation_id")
    _require_ref(fields["target_branch"], "target_branch")
    _require_sha(fields["base_sha"], "generation base_sha")
    _require_sha(fields["expected_landing_base_sha"], "expected_landing_base_sha")
    _require_digest(fields["config_digest"], "generation config_digest")
    _require_digest(fields["toolchain_digest"], "generation toolchain_digest")
    if type(fields["state"]) is not GenerationState:
        raise LandingPolicyError("generation state is invalid")
    landing_result = fields["landing_result"]
    if landing_result is not None and type(landing_result) is not LandingOutcome:
        raise LandingPolicyError("generation landing result is invalid")
    _require_optional_datetime(fields["sealed_at"], "generation sealed_at")
    _require_optional_text(fields["synthetic_commit_sha"], "synthetic_commit_sha")
    if fields["synthetic_commit_sha"] is not None:
        _require_sha(fields["synthetic_commit_sha"], "synthetic_commit_sha")
    if fields["tree_sha"] is not None:
        _require_sha(fields["tree_sha"], "tree_sha")
    _require_optional_text(fields["landing_fence"], "generation landing_fence")
    _require_bounded_text(fields["reason"], "generation reason", allow_empty=True)


def _validate_generation_related_records(
    fields: dict[str, object], repository: object, target: object
) -> None:
    sequences = (
        "candidate_versions",
        "validation_evidence_ids",
        "build_artifact_refs",
        "bisection_lineage",
    )
    for field_name in sequences:
        _require_sequence(fields[field_name], field_name)
    _require_text_sequence(
        fields["validation_evidence_ids"],
        "generation validation evidence",
    )
    _require_text_sequence(fields["bisection_lineage"], "bisection lineage")
    candidates = _require_sequence(fields["candidate_versions"], "candidate_versions")
    _rebuild_repository(cast(RepositoryIdentity, repository))
    _rebuild_target(cast(TargetPolicy, target))
    for candidate in candidates:
        if type(candidate) is not CandidateVersion:
            raise LandingPolicyError(
                "generation candidate is not a typed authority model"
            )
        _rebuild_candidate(candidate)
    artifacts = _require_sequence(fields["build_artifact_refs"], "build_artifact_refs")
    for artifact in artifacts:
        if type(artifact) is not ArtifactReference:
            raise LandingPolicyError(
                "generation artifact is not a typed authority model"
            )


def _validate_generation_typed_fields(fields: dict[str, object]) -> None:
    repository = fields["repository"]
    target = fields["target"]
    _validate_generation_identity_fields(fields, repository, target)
    _validate_generation_related_records(fields, repository, target)


def _rebuild_generation_raw_mapping(value: Generation) -> dict[str, object]:
    raw = _plain_model_mapping(value, "generation")
    raw_candidates = _require_sequence(
        raw.get("candidate_versions"), "candidate_versions"
    )
    raw_repository = _plain_payload_mapping(raw.get("repository"), "repository")
    _require_exact_field_keys(raw_repository, set(_REPOSITORY_FIELDS), "repository")
    _validate_repository_fields(raw_repository)
    raw_repository["configured_roots"] = _require_text_sequence(
        raw_repository["configured_roots"],
        "configured roots",
        maximum_bytes=4096,
    )
    raw["repository"] = raw_repository
    raw_target = _plain_payload_mapping(raw.get("target"), "target")
    _require_exact_field_keys(raw_target, set(_TARGET_FIELDS), "target")
    _validate_target_fields(raw_target)
    raw_target["capability_labels"] = _require_text_sequence(
        raw_target["capability_labels"], "target capabilities"
    )
    raw["target"] = raw_target
    raw_candidates_values: list[dict[str, object]] = []
    for item in raw_candidates:
        raw_candidate = _plain_payload_mapping(item, "candidate version")
        _require_exact_field_keys(
            raw_candidate, set(_CANDIDATE_FIELDS), "candidate version"
        )
        _validate_candidate_fields(raw_candidate)
        raw_candidates_values.append(raw_candidate)
    raw["candidate_versions"] = tuple(raw_candidates_values)
    raw_artifacts = _require_sequence(
        raw.get("build_artifact_refs"), "build_artifact_refs"
    )
    raw_artifact_values: list[dict[str, object]] = []
    for item in raw_artifacts:
        raw_artifact = _plain_payload_mapping(item, "artifact reference")
        raw_artifact_values.append(raw_artifact)
    raw["build_artifact_refs"] = tuple(raw_artifact_values)
    raw["validation_evidence_ids"] = _require_text_sequence(
        raw.get("validation_evidence_ids"),
        "generation validation evidence",
    )
    raw["bisection_lineage"] = _require_text_sequence(
        raw.get("bisection_lineage"), "bisection lineage"
    )
    return raw


def _rebuild_generation(value: object) -> Generation:
    if type(value) is not Generation:
        raise LandingPolicyError("generation is not a typed authority model")
    fields = _model_field_values(value, _GENERATION_FIELDS, "generation")
    _validate_generation_typed_fields(fields)
    raw = _rebuild_generation_raw_mapping(value)
    try:
        generation = Generation.model_validate(raw, strict=True)
    except _MALFORMED_INPUT_ERRORS as exc:
        raise LandingPolicyError("generation authority is invalid") from exc
    _validate_generation_content(generation)
    return generation


def _validate_generation_content_scalars(fields: dict[str, object]) -> None:
    _require_contract_version(fields["contract_version"], "generation contract_version")
    _require_bounded_text(fields["generation_id"], "generation_id")
    _rebuild_repository(fields["repository"])
    _require_ref(fields["target_branch"], "target_branch")
    _rebuild_target(fields["target"])
    _require_sha(fields["base_sha"], "generation base_sha")
    _require_sha(fields["expected_landing_base_sha"], "expected_landing_base_sha")
    _require_digest(fields["config_digest"], "generation config_digest")
    _require_digest(fields["toolchain_digest"], "generation toolchain_digest")
    if type(fields["state"]) is not GenerationState:
        raise LandingPolicyError("generation state is invalid")
    if (
        fields["landing_result"] is not None
        and type(fields["landing_result"]) is not LandingOutcome
    ):
        raise LandingPolicyError("generation landing result is invalid")
    _require_optional_datetime(fields["sealed_at"], "generation sealed_at")
    if fields["synthetic_commit_sha"] is not None:
        _require_sha(fields["synthetic_commit_sha"], "synthetic_commit_sha")
    if fields["tree_sha"] is not None:
        _require_sha(fields["tree_sha"], "tree_sha")


def _validate_generation_content_sequences(fields: dict[str, object]) -> None:
    candidates = _require_sequence(fields["candidate_versions"], "candidate_versions")
    for candidate in candidates:
        _rebuild_candidate(candidate)
    artifacts = _require_sequence(fields["build_artifact_refs"], "build_artifact_refs")
    for artifact in artifacts:
        if type(artifact) is not ArtifactReference:
            raise LandingPolicyError(
                "generation artifact is not a typed authority model"
            )
    evidence_ids = _require_sequence(
        fields["validation_evidence_ids"], "generation validation evidence"
    )
    if len(evidence_ids) > _MAX_EVIDENCE_ITEMS:
        raise LandingPolicyError(
            "generation validation evidence exceeds the bounded count"
        )
    for evidence_id in evidence_ids:
        _require_bounded_text(evidence_id, "generation validation evidence ID")
    _require_text_sequence(fields["bisection_lineage"], "bisection lineage")
    if fields["landing_fence"] is not None:
        _require_optional_fence(fields["landing_fence"], "generation landing_fence")
    _require_bounded_text(fields["reason"], "generation reason", allow_empty=True)


def _validate_generation_content(generation: Generation) -> None:
    fields = _model_field_values(generation, _GENERATION_FIELDS, "generation")
    _validate_generation_content_scalars(fields)
    _validate_generation_content_sequences(fields)


_CERTIFICATE_FIELDS = frozenset(
    {
        "certificate_id",
        "generation_id",
        "tree_sha",
        "gate_config_digest",
        "toolchain_digest",
        "target_host",
        "resource_digest",
        "evidence_digests",
        "blocking_gate_names",
        "issued_at",
        "profile_digest",
    }
)


def _rebuild_certificate(value: object) -> ValidationCertificate:
    if type(value) is not ValidationCertificate:
        raise LandingPolicyError("certificate is not a typed authority value")
    try:
        raw = _plain_payload_mapping(value.canonical_payload(), "certificate")
    except LandingPolicyError:
        raise
    except _MALFORMED_INPUT_ERRORS as exc:
        raise LandingPolicyError(
            "certificate authority could not be serialized"
        ) from exc
    _require_exact_field_keys(raw, set(_CERTIFICATE_FIELDS), "certificate")
    if set(raw) != _CERTIFICATE_FIELDS:
        raise LandingPolicyError("certificate authority fields are not exact")
    evidence_digests = _require_sequence(
        raw.get("evidence_digests"), "certificate evidence digests"
    )
    blocking_names = _require_sequence(
        raw.get("blocking_gate_names"), "certificate blocking gates"
    )
    certificate_id = _require_bounded_text(raw.get("certificate_id"), "certificate_id")
    generation_id = _require_bounded_text(raw.get("generation_id"), "generation_id")
    tree_sha = _require_sha(raw.get("tree_sha"), "certificate tree_sha")
    gate_config_digest = _require_digest(
        raw.get("gate_config_digest"), "gate_config_digest"
    )
    toolchain_digest = _require_digest(raw.get("toolchain_digest"), "toolchain_digest")
    target_host = _require_bounded_text(raw.get("target_host"), "target_host")
    resource_digest = _require_digest(raw.get("resource_digest"), "resource_digest")
    evidence_digest_values = tuple(
        _require_digest(item, "certificate evidence digest")
        for item in evidence_digests
    )
    blocking_gate_values = tuple(
        _require_bounded_text(item, "certificate blocking gate name")
        for item in blocking_names
    )
    issued_at = _require_datetime(raw.get("issued_at"), "issued_at")
    profile_digest = _require_digest(raw.get("profile_digest"), "profile_digest")
    try:
        certificate = ValidationCertificate(
            certificate_id=certificate_id,
            generation_id=generation_id,
            tree_sha=tree_sha,
            gate_config_digest=gate_config_digest,
            toolchain_digest=toolchain_digest,
            target_host=target_host,
            resource_digest=resource_digest,
            evidence_digests=evidence_digest_values,
            blocking_gate_names=blocking_gate_values,
            issued_at=issued_at,
            profile_digest=profile_digest,
        )
    except _MALFORMED_INPUT_ERRORS as exc:
        raise LandingPolicyError("certificate authority is invalid") from exc
    _validate_certificate_content(certificate)
    return certificate


def _validate_certificate_content(certificate: ValidationCertificate) -> None:
    for field_name in ("certificate_id", "generation_id", "target_host"):
        _require_bounded_text(getattr(certificate, field_name), field_name)
    _require_sha(certificate.tree_sha, "certificate tree_sha")
    for field_name in (
        "gate_config_digest",
        "toolchain_digest",
        "resource_digest",
        "profile_digest",
    ):
        _require_digest(getattr(certificate, field_name), field_name)
    _require_datetime(certificate.issued_at, "issued_at")
    evidence_digests = _require_sequence(
        certificate.evidence_digests, "certificate evidence digests"
    )
    blocking_gate_names = _require_sequence(
        certificate.blocking_gate_names, "certificate blocking gates"
    )
    if len(evidence_digests) > _MAX_EVIDENCE_ITEMS:
        raise LandingPolicyError("certificate evidence exceeds the bounded count")
    if len(blocking_gate_names) > _MAX_EVIDENCE_ITEMS:
        raise LandingPolicyError("certificate blocking gates exceed the bounded count")
    for digest in evidence_digests:
        _require_digest(digest, "certificate evidence digest")
    for gate_name in blocking_gate_names:
        _require_bounded_text(gate_name, "certificate blocking gate name")


_EVIDENCE_FIELDS = frozenset(
    {
        "evidence_id",
        "gate_name",
        "stage",
        "tree_sha",
        "generation_id",
        "gate_config_digest",
        "command_digest",
        "target_host",
        "toolchain_digest",
        "resource_digest",
        "profile_digest",
        "started_at",
        "finished_at",
        "outcome",
        "failure_class",
        "job_id",
        "dependency_job_ids",
        "baseline_tree_sha",
        "baseline_readable",
        "differential",
        "failure_ids",
        "pre_existing_failure_ids",
        "fixed_failure_ids",
        "log_refs",
        "artifact_refs",
        "stdout_tail",
        "stderr_tail",
        "exit_code",
        "snapshot_gate_deferred",
        "snapshot_gate_replayed",
        "detail",
    }
)
_EVIDENCE_SEQUENCE_FIELDS = (
    "dependency_job_ids",
    "failure_ids",
    "pre_existing_failure_ids",
    "fixed_failure_ids",
    "log_refs",
    "artifact_refs",
)


def _evidence_raw_mapping(value: GateEvidence) -> dict[str, object]:
    try:
        raw = _plain_payload_mapping(value.canonical_payload(), "evidence")
    except LandingPolicyError:
        raise
    except _MALFORMED_INPUT_ERRORS as exc:
        raise LandingPolicyError("evidence could not be serialized") from exc
    _require_exact_field_keys(raw, set(_EVIDENCE_FIELDS), "evidence")
    if set(raw) != _EVIDENCE_FIELDS:
        raise LandingPolicyError("evidence fields are not exact")
    return raw


def _rebuild_evidence_scalar_fields(
    raw: dict[str, object],
) -> tuple[str, str, ValidationStage, str, str | None]:
    evidence_id = _require_bounded_text(raw.get("evidence_id"), "evidence_id")
    gate_name = _require_bounded_text(raw.get("gate_name"), "gate_name")
    stage = _enum_value(raw.get("stage"), ValidationStage, "evidence stage")
    tree_sha = _require_sha(raw.get("tree_sha"), "evidence tree_sha")
    generation_id_value = raw.get("generation_id")
    generation_id = (
        None
        if generation_id_value is None
        else _require_bounded_text(generation_id_value, "generation_id")
    )
    return evidence_id, gate_name, stage, tree_sha, generation_id


def _rebuild_evidence_digest_fields(
    raw: dict[str, object],
) -> tuple[str, str, str, str, str, str, datetime, datetime, EvidenceOutcome]:
    gate_config_digest = _require_digest(
        raw.get("gate_config_digest"), "gate_config_digest"
    )
    command_digest = _require_digest(raw.get("command_digest"), "command_digest")
    target_host = _require_bounded_text(raw.get("target_host"), "target_host")
    toolchain_digest = _require_digest(raw.get("toolchain_digest"), "toolchain_digest")
    resource_digest = _require_digest(raw.get("resource_digest"), "resource_digest")
    profile_digest = _require_digest(raw.get("profile_digest"), "profile_digest")
    started_at = _require_datetime(raw.get("started_at"), "started_at")
    finished_at = _require_datetime(raw.get("finished_at"), "finished_at")
    outcome = _enum_value(raw.get("outcome"), EvidenceOutcome, "evidence outcome")
    return (
        gate_config_digest,
        command_digest,
        target_host,
        toolchain_digest,
        resource_digest,
        profile_digest,
        started_at,
        finished_at,
        outcome,
    )


def _rebuild_evidence_failure_class(
    raw: dict[str, object],
) -> ValidationFailureClass | None:
    failure_class_value = raw.get("failure_class")
    if failure_class_value is None:
        return None
    return _enum_value(
        failure_class_value,
        ValidationFailureClass,
        "evidence failure class",
    )


def _rebuild_evidence_sequences(raw: dict[str, object]) -> dict[str, tuple[str, ...]]:
    sequence_values: dict[str, tuple[str, ...]] = {}
    for field_name in _EVIDENCE_SEQUENCE_FIELDS:
        values = _require_sequence(
            raw.get(field_name),
            field_name,
            maximum=_MAX_EVIDENCE_SEQUENCE_ITEMS,
        )
        sequence_values[field_name] = tuple(
            _require_bounded_text(item, f"{field_name} entry") for item in values
        )
    return sequence_values


def _rebuild_evidence_text_fields(raw: dict[str, object]) -> tuple[str, str, str]:
    stdout_tail = _require_bounded_text(
        raw.get("stdout_tail"),
        "stdout_tail",
        maximum_bytes=_MAX_EVIDENCE_FIELD_BYTES,
        allow_empty=True,
    )
    stderr_tail = _require_bounded_text(
        raw.get("stderr_tail"),
        "stderr_tail",
        maximum_bytes=_MAX_EVIDENCE_FIELD_BYTES,
        allow_empty=True,
    )
    detail = _require_bounded_text(
        raw.get("detail"),
        "detail",
        maximum_bytes=_MAX_EVIDENCE_FIELD_BYTES,
        allow_empty=True,
    )
    return stdout_tail, stderr_tail, detail


def _rebuild_evidence_optional_fields(
    raw: dict[str, object],
) -> tuple[str | None, str | None, bool | None]:
    job_id_value = raw.get("job_id")
    job_id = (
        None if job_id_value is None else _require_bounded_text(job_id_value, "job_id")
    )
    baseline_tree_value = raw.get("baseline_tree_sha")
    baseline_tree_sha = (
        None
        if baseline_tree_value is None
        else _require_sha(baseline_tree_value, "baseline_tree_sha")
    )
    baseline_readable_value = raw.get("baseline_readable")
    baseline_readable = (
        None
        if baseline_readable_value is None
        else _require_bool(baseline_readable_value, "baseline_readable")
    )
    return job_id, baseline_tree_sha, baseline_readable


def _rebuild_evidence_flags(
    raw: dict[str, object],
) -> tuple[bool, bool, bool, int | None]:
    differential = _require_bool(raw.get("differential"), "differential")
    snapshot_gate_deferred = _require_bool(
        raw.get("snapshot_gate_deferred"), "snapshot_gate_deferred"
    )
    snapshot_gate_replayed = _require_bool(
        raw.get("snapshot_gate_replayed"), "snapshot_gate_replayed"
    )
    exit_code = _require_optional_int(raw.get("exit_code"), "exit_code")
    return differential, snapshot_gate_deferred, snapshot_gate_replayed, exit_code


def _check_evidence_total_bytes(evidence: GateEvidence) -> None:
    try:
        total_bytes = len(canonical_json(evidence.canonical_payload()).encode("utf-8"))
    except _MALFORMED_INPUT_ERRORS as exc:
        raise LandingPolicyError("evidence canonical form is invalid") from exc
    if total_bytes > _MAX_EVIDENCE_TOTAL_BYTES:
        raise LandingPolicyError("landing evidence exceeds the bounded size")


def _rebuild_evidence(value: object) -> GateEvidence:
    if type(value) is not GateEvidence:
        raise LandingPolicyError("evidence is not a typed value")
    raw = _evidence_raw_mapping(value)
    evidence_id, gate_name, stage, tree_sha, generation_id = (
        _rebuild_evidence_scalar_fields(raw)
    )
    (
        gate_config_digest,
        command_digest,
        target_host,
        toolchain_digest,
        resource_digest,
        profile_digest,
        started_at,
        finished_at,
        outcome,
    ) = _rebuild_evidence_digest_fields(raw)
    failure_class = _rebuild_evidence_failure_class(raw)
    sequence_values = _rebuild_evidence_sequences(raw)
    stdout_tail, stderr_tail, detail = _rebuild_evidence_text_fields(raw)
    job_id, baseline_tree_sha, baseline_readable = _rebuild_evidence_optional_fields(
        raw
    )
    differential, snapshot_gate_deferred, snapshot_gate_replayed, exit_code = (
        _rebuild_evidence_flags(raw)
    )
    try:
        evidence = GateEvidence(
            evidence_id=evidence_id,
            gate_name=gate_name,
            stage=stage,
            tree_sha=tree_sha,
            generation_id=generation_id,
            gate_config_digest=gate_config_digest,
            command_digest=command_digest,
            target_host=target_host,
            toolchain_digest=toolchain_digest,
            resource_digest=resource_digest,
            profile_digest=profile_digest,
            started_at=started_at,
            finished_at=finished_at,
            outcome=outcome,
            failure_class=failure_class,
            job_id=job_id,
            dependency_job_ids=sequence_values["dependency_job_ids"],
            baseline_tree_sha=baseline_tree_sha,
            baseline_readable=baseline_readable,
            differential=differential,
            failure_ids=sequence_values["failure_ids"],
            pre_existing_failure_ids=sequence_values["pre_existing_failure_ids"],
            fixed_failure_ids=sequence_values["fixed_failure_ids"],
            log_refs=sequence_values["log_refs"],
            artifact_refs=sequence_values["artifact_refs"],
            stdout_tail=stdout_tail,
            stderr_tail=stderr_tail,
            exit_code=exit_code,
            snapshot_gate_deferred=snapshot_gate_deferred,
            snapshot_gate_replayed=snapshot_gate_replayed,
            detail=detail,
        )
    except _MALFORMED_INPUT_ERRORS as exc:
        raise LandingPolicyError("evidence authority is invalid") from exc
    _check_evidence_total_bytes(evidence)
    return evidence


def _validate_evidence_bounds(evidence: tuple[GateEvidence, ...]) -> None:
    if len(evidence) > _MAX_EVIDENCE_ITEMS:
        raise LandingPolicyError("landing evidence exceeds the bounded count")
    for item in evidence:
        if not isinstance(item, GateEvidence):
            raise LandingPolicyError("evidence entries must be GateEvidence")
        # Preserve the constructor's useful count/size errors while allowing a
        # malformed model_copy to reach verify_landing and become a typed refusal.
        try:
            _rebuild_evidence(item)
        except LandingPolicyError as exc:
            message = str(exc)
            if "bounded count" in message or "bounded size" in message:
                raise


@dataclass(frozen=True, slots=True)
class CanonicalCheckoutState:
    """The trusted observation made while the canonical lease is held.

    The verifier never acquires this lease itself.  ``mutation_lease_held`` is
    proof supplied by the eventual controller that the cleanliness observation
    was made inside the repository-manager canonical mutation guard.
    """

    mutation_lease_held: bool
    clean: bool

    def __post_init__(self) -> None:
        _require_bool(self.mutation_lease_held, "mutation_lease_held")
        _require_bool(self.clean, "clean")


@dataclass(frozen=True, slots=True)
class TargetOccupancyState:
    """Bounded occupancy proof for the requested target branch.

    Paths and worktree contents are intentionally not part of this policy
    input.  The controller may retain those private diagnostics, but policy
    needs only the count of *other* worktrees that hold the target branch.
    """

    other_worktree_count: int

    def __post_init__(self) -> None:
        if type(self.other_worktree_count) is not int:
            raise LandingPolicyError("other_worktree_count must be an integer")
        if not 0 <= self.other_worktree_count <= _MAX_TARGET_HOLDERS:
            raise LandingPolicyError(
                f"other_worktree_count must be between 0 and {_MAX_TARGET_HOLDERS}"
            )


@dataclass(frozen=True, slots=True)
class LandingVerificationRequest:
    """Closed value input to :func:`verify_landing`.

    ``observed_target_sha`` and the canonical/occupancy snapshots must be
    collected immediately before the eventual update.  This pure checkpoint
    does not claim that observation and update are atomic; the later controller
    supplies that guarantee with its canonical lease and target CAS.
    """

    repository: RepositoryIdentity
    target_branch: str
    target: TargetPolicy
    expected_base_sha: str
    observed_target_sha: str
    expected_landing_fence: str | None
    observed_landing_fence: str | None
    generation: Generation | None
    certificate: ValidationCertificate | None
    canonical: CanonicalCheckoutState
    target_occupancy: TargetOccupancyState
    evidence: tuple[GateEvidence, ...] = ()
    # These are trusted anchors read from the durable certified-generation
    # authority by the later controller.  They must never be recomputed from
    # the request-local generation, certificate, or evidence.
    expected_certificate_digest: str | None = None
    expected_generation_id: str | None = None
    expected_synthetic_commit_sha: str | None = None

    def __post_init__(self) -> None:
        _validate_landing_request_scalars(self)
        _validate_landing_request_optional_anchors(self)
        _validate_landing_request_optional_models(self)
        _validate_landing_request_evidence_shape(self)
        _rebuild_landing_request_snapshot(self)


def _validate_landing_request_scalars(request: LandingVerificationRequest) -> None:
    if not isinstance(request.repository, RepositoryIdentity):
        raise LandingPolicyError("repository must be RepositoryIdentity")
    _require_ref(request.target_branch, "target_branch")
    if not isinstance(request.target, TargetPolicy):
        raise LandingPolicyError("target must be TargetPolicy")
    _require_sha(request.expected_base_sha, "expected_base_sha")
    _require_sha(request.observed_target_sha, "observed_target_sha")
    _require_optional_fence(request.expected_landing_fence, "expected_landing_fence")
    _require_optional_fence(request.observed_landing_fence, "observed_landing_fence")


def _validate_landing_request_optional_anchors(
    request: LandingVerificationRequest,
) -> None:
    if request.expected_certificate_digest is not None:
        _require_digest(
            request.expected_certificate_digest, "expected_certificate_digest"
        )
    if request.expected_generation_id is not None:
        _require_bounded_text(request.expected_generation_id, "expected_generation_id")
    if request.expected_synthetic_commit_sha is not None:
        _require_sha(
            request.expected_synthetic_commit_sha,
            "expected_synthetic_commit_sha",
        )


def _validate_landing_request_optional_models(
    request: LandingVerificationRequest,
) -> None:
    if request.generation is not None and not isinstance(
        request.generation, Generation
    ):
        raise LandingPolicyError("generation must be Generation or None")
    if request.certificate is not None and not isinstance(
        request.certificate, ValidationCertificate
    ):
        raise LandingPolicyError("certificate must be ValidationCertificate or None")
    if not isinstance(request.canonical, CanonicalCheckoutState):
        raise LandingPolicyError("canonical must be CanonicalCheckoutState")
    if not isinstance(request.target_occupancy, TargetOccupancyState):
        raise LandingPolicyError("target_occupancy must be TargetOccupancyState")


def _validate_landing_request_evidence_shape(
    request: LandingVerificationRequest,
) -> None:
    if type(request.evidence) is not tuple:
        raise LandingPolicyError("evidence must be an immutable tuple")
    if not all(isinstance(item, GateEvidence) for item in request.evidence):
        raise LandingPolicyError("evidence entries must be GateEvidence")
    _validate_evidence_bounds(request.evidence)


def _rebuild_landing_request_snapshot(request: LandingVerificationRequest) -> None:
    # Snapshot every valid authority value at the boundary.  A caller can
    # otherwise retain the mutable list supplied through Pydantic's
    # model_copy(update=...) escape hatch and mutate it after construction.
    # Invalid values remain available to verify_landing, which turns them
    # into a stable typed refusal rather than leaking an AttributeError.
    for field_name, rebuild in (
        ("repository", _rebuild_repository),
        ("target", _rebuild_target),
        ("generation", _rebuild_generation),
        ("certificate", _rebuild_certificate),
    ):
        value = getattr(request, field_name)
        if value is None:
            continue
        try:
            object.__setattr__(request, field_name, rebuild(value))
        except LandingPolicyError:
            pass
    rebuilt_evidence: list[GateEvidence] = []
    for item in request.evidence:
        try:
            rebuilt_evidence.append(_rebuild_evidence(item))
        except LandingPolicyError:
            rebuilt_evidence = []
            break
    if rebuilt_evidence:
        object.__setattr__(request, "evidence", tuple(rebuilt_evidence))


@dataclass(frozen=True, slots=True)
class LandingVerificationResult:
    """Typed accepted/refused result with no ambiguous partial success."""

    accepted: bool
    refusal_code: LandingRefusalCode | None = None
    detail: str = ""
    generation_id: str | None = None
    synthetic_commit_sha: str | None = None
    tree_sha: str | None = None
    certificate_digest: str | None = None
    landing_fence: str | None = None

    def __post_init__(self) -> None:
        _require_bool(self.accepted, "accepted")
        if self.accepted:
            _validate_accepted_landing_result(self)
        else:
            _validate_refused_landing_result(self)
        object.__setattr__(self, "detail", _bounded_detail(self.detail))

    @property
    def refused(self) -> bool:
        """Whether the policy refused the landing."""

        return not self.accepted

    @property
    def code(self) -> LandingRefusalCode | None:
        """Short alias used by adapters that expose a ``code`` field."""

        return self.refusal_code


def _validate_accepted_landing_result(result: LandingVerificationResult) -> None:
    if result.refusal_code is not None:
        raise LandingPolicyError("accepted result cannot carry a refusal")
    if result.generation_id is None:
        raise LandingPolicyError("accepted result requires generation_id")
    if result.synthetic_commit_sha is None:
        raise LandingPolicyError("accepted result requires synthetic_commit_sha")
    if result.tree_sha is None:
        raise LandingPolicyError("accepted result requires tree_sha")
    if result.certificate_digest is None:
        raise LandingPolicyError("accepted result requires certificate_digest")
    if result.landing_fence is None:
        raise LandingPolicyError("accepted result requires landing_fence")
    _require_bounded_text(result.generation_id, "generation_id")
    _require_sha(result.synthetic_commit_sha, "synthetic_commit_sha")
    _require_sha(result.tree_sha, "tree_sha")
    _require_digest(result.certificate_digest, "certificate_digest")
    _require_optional_fence(result.landing_fence, "landing_fence")


def _validate_refused_landing_result(result: LandingVerificationResult) -> None:
    if type(result.refusal_code) is not LandingRefusalCode:
        raise LandingPolicyError("refused result requires one LandingRefusalCode")
    if any(
        value is not None
        for value in (
            result.generation_id,
            result.synthetic_commit_sha,
            result.tree_sha,
            result.certificate_digest,
            result.landing_fence,
        )
    ):
        raise LandingPolicyError(
            "refused result cannot carry accepted landing identity"
        )


def _refuse(code: LandingRefusalCode, detail: str) -> LandingVerificationResult:
    return LandingVerificationResult(
        accepted=False,
        refusal_code=code,
        detail=_bounded_detail(detail),
    )


def _verify_landing_authority(
    request: LandingVerificationRequest, ctx: dict[str, Any]
) -> LandingVerificationResult | None:
    """Stage 1: request type + presence of the immutable authority fields.

    Extracted verbatim from ``verify_landing``'s opening checks — same order,
    same refusal codes.
    """
    if type(request) is not LandingVerificationRequest:
        return _refuse(
            LandingRefusalCode.REQUEST_INVALID,
            "landing request is not a closed typed value",
        )

    # Keep missing-authority priority stable before inspecting any mutable or
    # potentially malformed model_copy payload.
    try:
        request_generation = request.generation
        request_certificate = request.certificate
    except _MALFORMED_INPUT_ERRORS:
        return _refuse(
            LandingRefusalCode.REQUEST_INVALID,
            "landing request authority fields are unavailable",
        )
    if request_generation is None:
        return _refuse(
            LandingRefusalCode.GENERATION_REQUIRED,
            "a sealed landing generation is required",
        )
    if request_certificate is None:
        return _refuse(
            LandingRefusalCode.CERTIFICATE_REQUIRED,
            "a certification certificate is required",
        )
    ctx["request_generation"] = request_generation
    ctx["request_certificate"] = request_certificate
    return None


def _verify_landing_identity_fields(
    request: LandingVerificationRequest, ctx: dict[str, Any]
) -> LandingVerificationResult | None:
    """Stage 2: rebuild the requested repository/target/base/fence identity.

    Extracted verbatim from ``verify_landing``.
    """
    try:
        repository = _rebuild_repository(request.repository)
        target = _rebuild_target(request.target)
        target_branch = _require_ref(request.target_branch, "target_branch")
        expected_base_sha = _require_sha(request.expected_base_sha, "expected_base_sha")
        observed_target_sha = _require_sha(
            request.observed_target_sha, "observed_target_sha"
        )
        expected_fence = _require_optional_fence(
            request.expected_landing_fence, "expected_landing_fence"
        )
        observed_fence = _require_optional_fence(
            request.observed_landing_fence, "observed_landing_fence"
        )
    except _MALFORMED_INPUT_ERRORS:
        return _refuse(
            LandingRefusalCode.REQUEST_INVALID,
            "landing request identity or observation is invalid",
        )
    ctx["repository"] = repository
    ctx["target"] = target
    ctx["target_branch"] = target_branch
    ctx["expected_base_sha"] = expected_base_sha
    ctx["observed_target_sha"] = observed_target_sha
    ctx["expected_fence"] = expected_fence
    ctx["observed_fence"] = observed_fence
    return None


def _verify_landing_generation_rebuild(
    request: LandingVerificationRequest, ctx: dict[str, Any]
) -> LandingVerificationResult | None:
    """Stage 3: rebuild the generation authority. Extracted verbatim from
    ``verify_landing``.
    """
    try:
        generation = _rebuild_generation(ctx["request_generation"])
    except _MALFORMED_INPUT_ERRORS:
        return _refuse(
            LandingRefusalCode.GENERATION_INVALID,
            "generation authority could not be rebuilt",
        )
    ctx["generation"] = generation
    return None


def _verify_landing_certificate_rebuild(
    request: LandingVerificationRequest, ctx: dict[str, Any]
) -> LandingVerificationResult | None:
    """Stage 4: rebuild the certificate authority. Extracted verbatim from
    ``verify_landing``.
    """
    try:
        certificate = _rebuild_certificate(ctx["request_certificate"])
    except _MALFORMED_INPUT_ERRORS:
        return _refuse(
            LandingRefusalCode.CERTIFICATE_INVALID,
            "certificate authority could not be rebuilt",
        )
    ctx["certificate"] = certificate
    return None


def _verify_landing_evidence_rebuild(
    request: LandingVerificationRequest, ctx: dict[str, Any]
) -> LandingVerificationResult | None:
    """Stage 5: rebuild the validation evidence tuple. Extracted verbatim
    from ``verify_landing``.
    """
    rebuilt_evidence: list[GateEvidence] = []
    try:
        if type(request.evidence) is not tuple:
            raise LandingPolicyError("evidence must be an immutable tuple")
        for item in request.evidence:
            rebuilt_evidence.append(_rebuild_evidence(item))
        evidence = tuple(rebuilt_evidence)
        _validate_evidence_bounds(evidence)
    except _MALFORMED_INPUT_ERRORS:
        return _refuse(
            LandingRefusalCode.EVIDENCE_INVALID,
            "validation evidence could not be rebuilt",
        )
    ctx["evidence"] = evidence
    return None


def _verify_landing_generation_identity(
    request: LandingVerificationRequest, ctx: dict[str, Any]
) -> LandingVerificationResult | None:
    """Stage 6: derived generation id + durable generation anchor checks.

    Extracted verbatim from ``verify_landing``.
    """
    generation = ctx["generation"]
    try:
        expected_generation_id = Generation.derive_id(
            repository_id=generation.repository.repository_id,
            target_branch=generation.target_branch,
            base_sha=generation.base_sha,
            candidate_versions=tuple(generation.candidate_versions),
            config_digest=generation.config_digest,
            toolchain_digest=generation.toolchain_digest,
        )
    except ValueError:
        return _refuse(
            LandingRefusalCode.GENERATION_INVALID,
            "generation identity could not be derived",
        )
    if generation.generation_id != expected_generation_id:
        return _refuse(
            LandingRefusalCode.GENERATION_ID_MISMATCH,
            "generation identity does not match immutable membership",
        )
    if request.expected_generation_id is None:
        return _refuse(
            LandingRefusalCode.GENERATION_ANCHOR_REQUIRED,
            "durable generation identity anchor is required",
        )
    try:
        expected_generation_anchor = _require_bounded_text(
            request.expected_generation_id, "expected_generation_id"
        )
    except _MALFORMED_INPUT_ERRORS:
        return _refuse(
            LandingRefusalCode.REQUEST_INVALID,
            "generation identity anchor is invalid",
        )
    if expected_generation_anchor != generation.generation_id:
        return _refuse(
            LandingRefusalCode.GENERATION_ANCHOR_MISMATCH,
            "generation identity anchor does not match durable authority",
        )
    return None


def _verify_landing_generation_state(
    request: LandingVerificationRequest, ctx: dict[str, Any]
) -> LandingVerificationResult | None:
    """Stage 7: certified state, synthetic commit anchor, and landing fence
    presence. Extracted verbatim from ``verify_landing``.
    """
    generation = ctx["generation"]
    if generation.state is not GenerationState.CERTIFIED:
        return _refuse(
            LandingRefusalCode.GENERATION_NOT_CERTIFIED,
            "generation is not certified for landing",
        )
    if generation.synthetic_commit_sha is None or generation.tree_sha is None:
        return _refuse(
            LandingRefusalCode.GENERATION_INCOMPLETE,
            "certified generation is missing its immutable commit or tree",
        )
    if request.expected_synthetic_commit_sha is None:
        return _refuse(
            LandingRefusalCode.GENERATION_ANCHOR_REQUIRED,
            "durable synthetic commit anchor is required",
        )
    try:
        expected_synthetic_commit_sha = _require_sha(
            request.expected_synthetic_commit_sha,
            "expected_synthetic_commit_sha",
        )
    except _MALFORMED_INPUT_ERRORS:
        return _refuse(
            LandingRefusalCode.REQUEST_INVALID,
            "synthetic commit anchor is invalid",
        )
    if expected_synthetic_commit_sha != generation.synthetic_commit_sha:
        return _refuse(
            LandingRefusalCode.GENERATION_ANCHOR_MISMATCH,
            "synthetic commit anchor does not match durable authority",
        )
    if generation.landing_fence is None:
        return _refuse(
            LandingRefusalCode.FENCE_REQUIRED,
            "certified generation is missing its landing fence",
        )
    return None


def _verify_landing_certificate_linkage(
    request: LandingVerificationRequest, ctx: dict[str, Any]
) -> LandingVerificationResult | None:
    """Stage 8: certificate <-> generation linkage. Extracted verbatim from
    ``verify_landing``.
    """
    generation = ctx["generation"]
    certificate = ctx["certificate"]
    if certificate.generation_id != generation.generation_id:
        return _refuse(
            LandingRefusalCode.CERTIFICATE_GENERATION_MISMATCH,
            "certificate and generation identities differ",
        )
    if certificate.tree_sha != generation.tree_sha:
        return _refuse(
            LandingRefusalCode.CERTIFICATE_TREE_MISMATCH,
            "certificate and generation trees differ",
        )
    if (
        certificate.gate_config_digest != generation.config_digest
        or certificate.toolchain_digest != generation.toolchain_digest
    ):
        return _refuse(
            LandingRefusalCode.CERTIFICATE_INPUT_MISMATCH,
            "certificate inputs differ from generation authority",
        )
    return None


def _verify_landing_evidence_linkage(
    request: LandingVerificationRequest, ctx: dict[str, Any]
) -> LandingVerificationResult | None:
    """Stage 9: generation <-> rebuilt-evidence identity linkage. Extracted
    verbatim from ``verify_landing``.
    """
    generation = ctx["generation"]
    evidence = ctx["evidence"]
    supplied_evidence_ids = tuple(item.evidence_id for item in evidence)
    expected_evidence_ids = tuple(generation.validation_evidence_ids)
    if (
        len(supplied_evidence_ids) != len(set(supplied_evidence_ids))
        or tuple(sorted(supplied_evidence_ids)) != expected_evidence_ids
    ):
        return _refuse(
            LandingRefusalCode.CERTIFICATE_INPUT_MISMATCH,
            "generation evidence identities differ from rebuilt evidence",
        )
    return None


def _verify_landing_certificate_validity(
    request: LandingVerificationRequest, ctx: dict[str, Any]
) -> LandingVerificationResult | None:
    """Stage 10: evidence digest match + certificate cryptographic validity.

    Extracted verbatim from ``verify_landing``.
    """
    certificate = ctx["certificate"]
    evidence = ctx["evidence"]
    try:
        evidence_digests = tuple(sorted(item.digest for item in evidence))
    except ValueError:
        return _refuse(
            LandingRefusalCode.EVIDENCE_INVALID,
            "validation evidence digest could not be derived",
        )
    if tuple(certificate.evidence_digests) != evidence_digests:
        return _refuse(
            LandingRefusalCode.CERTIFICATE_INVALID,
            "certificate evidence content differs from rebuilt evidence",
        )
    try:
        certificate_check = verify_certificate(certificate, evidence)
        certificate_digest = certificate.digest
        if type(certificate_check.valid) is not bool:
            raise LandingPolicyError("certificate verification result is invalid")
    except ValueError:
        return _refuse(
            LandingRefusalCode.CERTIFICATE_INVALID,
            "certificate verification failed safely",
        )
    if not certificate_check.valid:
        return _refuse(
            LandingRefusalCode.CERTIFICATE_INVALID,
            "certificate evidence is not valid for landing",
        )
    ctx["certificate_digest"] = certificate_digest
    return None


def _verify_landing_certificate_anchor(
    request: LandingVerificationRequest, ctx: dict[str, Any]
) -> LandingVerificationResult | None:
    """Stage 11: durable certificate content anchor. Extracted verbatim from
    ``verify_landing``.
    """
    certificate_digest = ctx["certificate_digest"]
    if request.expected_certificate_digest is None:
        return _refuse(
            LandingRefusalCode.CERTIFICATE_ANCHOR_REQUIRED,
            "durable certificate content anchor is required",
        )
    try:
        expected_certificate_digest = _require_digest(
            request.expected_certificate_digest, "expected_certificate_digest"
        )
    except _MALFORMED_INPUT_ERRORS:
        return _refuse(
            LandingRefusalCode.REQUEST_INVALID,
            "certificate content anchor is invalid",
        )
    if expected_certificate_digest != certificate_digest:
        return _refuse(
            LandingRefusalCode.CERTIFICATE_ANCHOR_MISMATCH,
            "certificate content anchor does not match durable authority",
        )
    return None


def _verify_landing_target_state(
    request: LandingVerificationRequest, ctx: dict[str, Any]
) -> LandingVerificationResult | None:
    """Stage 12: requested repository/target/base match the generation.

    Extracted verbatim from ``verify_landing``.
    """
    generation = ctx["generation"]
    repository = ctx["repository"]
    target = ctx["target"]
    target_branch = ctx["target_branch"]
    expected_base_sha = ctx["expected_base_sha"]
    observed_target_sha = ctx["observed_target_sha"]
    if generation.repository != repository:
        return _refuse(
            LandingRefusalCode.REPOSITORY_MISMATCH,
            "generation repository does not match the requested repository",
        )
    if generation.target_branch != target_branch or generation.target != target:
        return _refuse(
            LandingRefusalCode.TARGET_MISMATCH,
            "generation target does not match the requested target",
        )
    if (
        generation.base_sha != generation.expected_landing_base_sha
        or generation.expected_landing_base_sha != expected_base_sha
    ):
        return _refuse(
            LandingRefusalCode.EXPECTED_BASE_MISMATCH,
            "generation expected landing base does not match the request",
        )
    if observed_target_sha != expected_base_sha:
        return _refuse(
            LandingRefusalCode.TARGET_MOVED,
            "target branch moved after the expected base was captured",
        )
    return None


def _verify_landing_fence_state(
    request: LandingVerificationRequest, ctx: dict[str, Any]
) -> LandingVerificationResult | None:
    """Stage 13: expected/observed fence presence and freshness. Extracted
    verbatim from ``verify_landing``.
    """
    generation = ctx["generation"]
    expected_fence = ctx["expected_fence"]
    observed_fence = ctx["observed_fence"]
    if expected_fence is None or observed_fence is None:
        return _refuse(
            LandingRefusalCode.FENCE_REQUIRED,
            "an expected and observed landing fence are required",
        )
    if generation.landing_fence != expected_fence or observed_fence != expected_fence:
        return _refuse(
            LandingRefusalCode.STALE_FENCE,
            "the observed landing fence is not the current expected fence",
        )
    return None


def _verify_landing_local_safety(
    request: LandingVerificationRequest, ctx: dict[str, Any]
) -> LandingVerificationResult | None:
    """Stage 14: canonical checkout cleanliness/lease + target occupancy.

    Extracted verbatim from ``verify_landing``.
    """
    try:
        if type(request.canonical) is not CanonicalCheckoutState:
            raise LandingPolicyError("canonical observation is invalid")
        if type(request.target_occupancy) is not TargetOccupancyState:
            raise LandingPolicyError("occupancy observation is invalid")
        lease_held = _require_bool(
            request.canonical.mutation_lease_held, "mutation_lease_held"
        )
        clean = _require_bool(request.canonical.clean, "clean")
        occupancy = request.target_occupancy.other_worktree_count
        if type(occupancy) is not int or not 0 <= occupancy <= _MAX_TARGET_HOLDERS:
            raise LandingPolicyError("occupancy is invalid")
    except _MALFORMED_INPUT_ERRORS:
        return _refuse(
            LandingRefusalCode.REQUEST_INVALID,
            "canonical or occupancy observation is invalid",
        )
    if not lease_held:
        return _refuse(
            LandingRefusalCode.CANONICAL_LEASE_REQUIRED,
            "canonical cleanliness requires its mutation lease",
        )
    if not clean:
        return _refuse(
            LandingRefusalCode.CANONICAL_DIRTY,
            "canonical checkout is not clean",
        )
    if occupancy:
        return _refuse(
            LandingRefusalCode.TARGET_OCCUPIED,
            "target branch is occupied by another worktree",
        )
    return None


def _build_landing_result(ctx: dict[str, Any]) -> LandingVerificationResult:
    """Final stage: construct the accepted result. Extracted verbatim from
    ``verify_landing``.
    """
    generation = ctx["generation"]
    certificate_digest = ctx["certificate_digest"]
    expected_fence = ctx["expected_fence"]
    try:
        return LandingVerificationResult(
            accepted=True,
            generation_id=generation.generation_id,
            synthetic_commit_sha=generation.synthetic_commit_sha,
            tree_sha=generation.tree_sha,
            certificate_digest=certificate_digest,
            landing_fence=expected_fence,
        )
    except ValueError:
        return _refuse(
            LandingRefusalCode.REQUEST_INVALID,
            "landing result could not be constructed",
        )


# Deterministic check order (a retry sees the same stable refusal for the
# same snapshot): immutable authority (generation/certificate) first, then
# identity/base/fence, then the local safety observations. Each stage reads
# and writes ``ctx`` explicitly rather than closing over locals, but the
# tuple order below IS the original function's top-to-bottom statement
# order -- reordering this tuple would change verify_landing's behavior.
_LANDING_VERIFICATION_STAGES: tuple[
    Callable[
        [LandingVerificationRequest, dict[str, Any]], LandingVerificationResult | None
    ],
    ...,
] = (
    _verify_landing_authority,
    _verify_landing_identity_fields,
    _verify_landing_generation_rebuild,
    _verify_landing_certificate_rebuild,
    _verify_landing_evidence_rebuild,
    _verify_landing_generation_identity,
    _verify_landing_generation_state,
    _verify_landing_certificate_linkage,
    _verify_landing_evidence_linkage,
    _verify_landing_certificate_validity,
    _verify_landing_certificate_anchor,
    _verify_landing_target_state,
    _verify_landing_fence_state,
    _verify_landing_local_safety,
)


def verify_landing(request: LandingVerificationRequest) -> LandingVerificationResult:
    """Verify one certified, fenced landing without performing any effect.

    Checks run in a deterministic order so a retry receives the same stable
    refusal for the same snapshot.  The order starts with immutable authority
    (generation/certificate), then identity/base/fence, then the local safety
    observations.  No result from this function authorizes a caller to skip a
    fresh target CAS or canonical lease check.
    """
    ctx: dict[str, Any] = {}
    for stage in _LANDING_VERIFICATION_STAGES:
        refusal = stage(request, ctx)
        if refusal is not None:
            return refusal
    return _build_landing_result(ctx)


def verify_landability(
    request: LandingVerificationRequest,
) -> LandingVerificationResult:
    """Compatibility spelling for callers that name the policy landability."""

    return verify_landing(request)


__all__ = [
    "CanonicalCheckoutState",
    "LandingPolicyError",
    "LandingRefusalCode",
    "LandingVerificationRequest",
    "LandingVerificationResult",
    "TargetOccupancyState",
    "verify_landability",
    "verify_landing",
]
