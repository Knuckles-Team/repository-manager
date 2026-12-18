"""The typed refusal of the workspace checkout and version-control tools, and its closed codes."""

from __future__ import annotations

WORKSPACE_STATE_ILLEGAL = "WORKSPACE_STATE_ILLEGAL"
WORKSPACE_FORBIDDEN = "WORKSPACE_FORBIDDEN"
WORKSPACE_NOT_FOUND = "WORKSPACE_NOT_FOUND"
LANE_QUOTA_EXCEEDED = "LANE_QUOTA_EXCEEDED"
PATH_ESCAPE = "PATH_ESCAPE"
WORKSPACE_LOCATION_UNREACHABLE = "WORKSPACE_LOCATION_UNREACHABLE"
INVALID_ARGUMENT = "INVALID_ARGUMENT"
GIT_WRITE_STATE_ILLEGAL = "GIT_WRITE_STATE_ILLEGAL"
GIT_WRITE_NOT_APPROVED = "GIT_WRITE_NOT_APPROVED"
GIT_WRITE_DIGEST_MISMATCH = "GIT_WRITE_DIGEST_MISMATCH"
GIT_WRITE_SELF_APPROVAL = "GIT_WRITE_SELF_APPROVAL"


class WorkspaceRefusal(Exception):
    """A typed refusal; the text is ``CODE: detail`` and never holds a credential."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)
