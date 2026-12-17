"""The steps of a propagation as typed operations (RM-RELEASE-R022).

Each step takes one typed request and answers with one typed receipt, so a
job runner can run a step on its own and a record store can hold the receipt.
The receipt of a step names the commit it applies to and, for the steps that
produce an artifact, the digest of that artifact.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

STEPS = ("commit", "validate", "publish", "push", "release", "image")
RECEIPT_KEYS = {
    "commit": "commit_receipt",
    "validate": "receipt",
    "publish": "publish_receipt",
    "push": "push_receipt",
    "release": "release_receipt",
    "image": "image_receipt",
}
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_VERSION = re.compile(r"\d+\.\d+\.\d+")


@dataclass(frozen=True)
class StepRequest:
    """One step for one repository of one propagation."""

    step: str
    package: str
    version: str
    repo: str

    def __post_init__(self) -> None:
        if self.step not in STEPS:
            raise ValueError(f"unknown step {self.step!r}; expected one of {STEPS}")
        if not _VERSION.fullmatch(self.version):
            raise ValueError(f"version must be MAJOR.MINOR.PATCH, got {self.version!r}")
        if not self.package or not self.repo:
            raise ValueError("a step names its package and its repository")


@dataclass(frozen=True)
class StepReceipt:
    """What a step did, bound to the commit and, where there is one, the digest."""

    step: str
    package: str
    version: str
    repo: str
    state: str
    commit: str | None
    digest: str | None
    command_sha256: str | None
    exit: int | None
    at: str | None
    cause: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def digest_of(output: str) -> str | None:
    """The artifact digest a declared command reports: its last ``sha256:`` token."""

    found = _DIGEST.findall(output)
    return found[-1] if found else None


def receipt_from(request: StepRequest, rec: dict[str, Any] | None) -> StepReceipt:
    """The typed receipt of a step, read from the ledger record of its repository."""

    rec = rec or {}
    raw = rec.get(RECEIPT_KEYS[request.step]) or {}
    return StepReceipt(
        step=request.step,
        package=request.package,
        version=request.version,
        repo=request.repo,
        state=str(rec.get("state") or "planned"),
        commit=raw.get("commit") or rec.get("commit"),
        digest=raw.get("digest"),
        command_sha256=raw.get("command_sha256"),
        exit=raw.get("exit"),
        at=raw.get("at"),
        cause=raw.get("cause") or rec.get("error"),
    )
