"""Frozen models and refusal codes of the source-changeset workflows."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from repository_manager.development.serialization import canonical_digest


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class ImportRefusal(StrEnum):
    """RM-SCM-R001.4: why a history import stopped."""

    IMPORT_TREE_MISMATCH = "IMPORT_TREE_MISMATCH"
    IMPORT_SHALLOW_HISTORY = "IMPORT_SHALLOW_HISTORY"
    IMPORT_EMPTY_COMMIT = "IMPORT_EMPTY_COMMIT"


class MirrorRefusal(StrEnum):
    """RM-SCM-R002.4: why a mirror sync stopped."""

    MIRROR_DIVERGED = "MIRROR_DIVERGED"
    MIRROR_TREE_MISMATCH = "MIRROR_TREE_MISMATCH"


class WaveRefusal(StrEnum):
    """RM-SCM-R004.2: why a wave step stopped."""

    WAVE_ENTRY_UNMET = "WAVE_ENTRY_UNMET"


class SourceChangesetRefused(RuntimeError):
    """A typed refusal; carries its code and writes nothing further."""

    def __init__(self, code: StrEnum, detail: str = "") -> None:
        super().__init__(f"{code.value}: {detail}" if detail else code.value)
        self.code = code
        self.detail = detail


class ImportPlan(_Frozen):
    """What to import: one repository's history over some refs."""

    repo: str = Field(min_length=1)
    remote: str = Field(min_length=1)
    refs: tuple[str, ...] = ("HEAD",)
    first_commit: str | None = None
    last_commit: str | None = None


class ImportReceipt(_Frozen):
    """Evidence of one import: range, counts and one tree result per commit."""

    repo: str
    first_commit: str | None
    last_commit: str | None
    commits: int
    changesets: int
    tree_hash_matches: tuple[bool, ...]


class MirrorTarget(_Frozen):
    repo: str = Field(min_length=1)
    host: str = Field(min_length=1)
    remote: str = Field(min_length=1)
    branch: str = Field(min_length=1)


class MirrorReceipt(_Frozen):
    changeset_id: str
    commit_sha: str
    tree_hash: str
    host: str


class WaveReceipt(_Frozen):
    wave: str
    repo: str
    primary: str  # "engine" or "git"
    import_digest: str | None
    mirror_hosts: tuple[str, ...] = ()
