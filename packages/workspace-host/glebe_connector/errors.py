"""The closed refusal codes of the workspace host and the one exception that carries them."""

from __future__ import annotations

WORKSPACE_NOT_FOUND = "WORKSPACE_NOT_FOUND"
WORKSPACE_STATE_ILLEGAL = "WORKSPACE_STATE_ILLEGAL"
WORKSPACE_FORBIDDEN = "WORKSPACE_FORBIDDEN"
WORKSPACE_TRUST_REQUIRED = "WORKSPACE_TRUST_REQUIRED"
WORKSPACE_TRUST_STATE_ILLEGAL = "WORKSPACE_TRUST_STATE_ILLEGAL"
TERMINAL_STATE_ILLEGAL = "TERMINAL_STATE_ILLEGAL"
TASK_STATE_ILLEGAL = "TASK_STATE_ILLEGAL"
RELAY_STATE_ILLEGAL = "RELAY_STATE_ILLEGAL"
WORKSPACE_LOCATION_UNREACHABLE = "WORKSPACE_LOCATION_UNREACHABLE"
PATH_ESCAPE = "PATH_ESCAPE"
FILE_NOT_FOUND = "FILE_NOT_FOUND"
FILE_CONFLICT = "FILE_CONFLICT"
FILE_TOO_LARGE = "FILE_TOO_LARGE"
ENVIRONMENT_UNRESOLVED = "ENVIRONMENT_UNRESOLVED"
REFERENCE_UNRESOLVED = "SECRET_REFERENCE_UNRESOLVED"
CHANNEL_LIMIT = "CHANNEL_LIMIT"
WATCH_OVERFLOW = "WATCH_OVERFLOW"
TERMINAL_LIMIT = "TERMINAL_LIMIT"
TERMINAL_FRAME_INVALID = "TERMINAL_FRAME_INVALID"
TOOL_NOT_ADMITTED = "TOOL_NOT_ADMITTED"
CHANNEL_RESUME_EXPIRED = "CHANNEL_RESUME_EXPIRED"


class Refusal(Exception):
    """A typed refusal: ``code`` is one closed name and the text never holds a secret value.

    The served text is ``CODE: detail`` so the door passes the code through unchanged.
    """

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)


class FileConflict(Refusal):
    """A stale write: ``current_rev`` is the revision the file holds now."""

    def __init__(self, detail: str, current_rev: str | None) -> None:
        self.current_rev = current_rev
        suffix = f" current_rev={current_rev}" if current_rev else ""
        super().__init__(FILE_CONFLICT, f"{detail}{suffix}")
