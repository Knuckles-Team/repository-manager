"""The typed refusals of the release train; a refusal leaves every record as it was."""

from __future__ import annotations

CODES = (
    "ILLEGAL_TRANSITION",
    "RELEASE_DEPENDENCY_UNMET",
    "RELEASE_ORDER_CYCLE",
    "RELEASE_PACKAGE_AMBIGUOUS",
    "RELEASE_VERSION_UNREADABLE",
    "PHASE_ORDER_VIOLATION",
    "TRAIN_NOT_RUNNING",
    "TRAIN_INCOMPLETE",
    "UNKNOWN_PACKAGE",
    "CANDIDATE_STATE_MISMATCH",
    "CANDIDATE_REFUSED",
    "TRAIN_RECORD_UNREADABLE",
)


class Refusal(Exception):
    """A typed refusal of one event."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail
