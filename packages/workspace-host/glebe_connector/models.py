"""The closed records the host stores and serves (``schema_version`` 1)."""

from __future__ import annotations

import base64
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from glebe_connector.settings import Location

SCHEMA_VERSION = 1

FileKind = Literal["file", "dir", "symlink", "unknown"]
WatchKind = Literal["created", "modified", "deleted", "overflow", "rescan"]
Encoding = Literal["utf-8", "base64"]

#: A text field that carries file content or a credential; the SDK redaction keeps it
#: out of logs and traces. It is inline in the schema (the SDK alias is a `$ref`).
SecretText = Annotated[str, Field(json_schema_extra={"x-secret-bearing": True})]


class _Closed(BaseModel):
    model_config = ConfigDict(extra="forbid")


class State(StrEnum):
    """The six workspace states (``data-model.md``)."""

    ABSENT = "Absent"
    PROVISIONING = "Provisioning"
    READY = "Ready"
    SUSPENDED = "Suspended"
    FAILED = "Failed"
    STOPPED = "Stopped"


class Event(StrEnum):
    """The workspace events."""

    OPEN = "Open"
    PROVISIONED = "Provisioned"
    PROVISION_FAILED = "ProvisionFailed"
    SUSPEND = "Suspend"
    RESUME = "Resume"
    RESUME_FAILED = "ResumeFailed"
    FAIL = "Fail"
    RETRY = "Retry"
    STOP = "Stop"


class Trust(StrEnum):
    """The two trust states."""

    UNTRUSTED = "Untrusted"
    TRUSTED = "Trusted"


class TrustEvent(StrEnum):
    """The trust events."""

    GRANT = "Grant"
    REVOKE = "Revoke"
    HOST_CHANGED = "HostChanged"


class SecretRefView(_Closed):
    """A secret reference as served: the variable name and the scheme, never the path."""

    name: str
    scheme: Literal["env", "openbao"]


class EnvironmentStatus(StrEnum):
    """How far the environment of a workspace has been resolved."""

    PENDING_TRUST = "pending_trust"
    RESOLVED = "resolved"
    UNRESOLVED = "unresolved"


class Environment(_Closed):
    """The resolved environment of a workspace: version strings only."""

    source: Literal["container", "manifest", "host", "unresolved"] = "unresolved"
    status: EnvironmentStatus = EnvironmentStatus.PENDING_TRUST
    versions: dict[str, str] = Field(default_factory=dict)


class Workspace(_Closed):
    """The served workspace record."""

    id: str
    tenant: str
    repository: str
    branch: str
    revision: str | None = None
    provider: Literal["host", "graph"] = "host"
    location: Location
    principal: str = ""
    state: State
    trust: Trust = Trust.UNTRUSTED
    environment: Environment = Field(default_factory=Environment)
    secret_refs: list[SecretRefView] = Field(default_factory=list)
    denied: list[str] = Field(default_factory=list)
    rev: int = 0
    updated_at: str = ""
    schema_version: int = SCHEMA_VERSION


class StoredWorkspace(Workspace):
    """The stored body: the served fields plus the three that never leave the host."""

    root: str = ""
    checkout_id: str = ""
    fence_token: str = Field(default="", repr=False)
    secret_targets: dict[str, str] = Field(default_factory=dict, repr=False)

    def served(self, trust: Trust) -> Workspace:
        """The record a caller may see: no root, checkout id, fence token or reference path.

        ``trust`` is read from the trust table by the caller; the stored body holds no copy.
        """
        body = self.model_dump(include=set(Workspace.model_fields))
        body["trust"] = trust
        return Workspace.model_validate(body)


class TrustRecord(_Closed):
    """One trust record per principal, repository and location."""

    principal: str
    repository: str
    location: str
    state: Trust = Trust.UNTRUSTED
    host_id: str = ""
    rev: int = 0
    schema_version: int = SCHEMA_VERSION


class FileEntry(_Closed):
    """One directory entry, read from the file system."""

    name: str
    kind: FileKind
    size: int = 0
    mtime_ns: int = 0
    rev: str = ""
    secret_hint: bool = False
    link_target: str | None = None
    schema_version: int = SCHEMA_VERSION


class FilePage(_Closed):
    """One page of at most 1000 entries."""

    entries: list[FileEntry]
    next_cursor: str | None = None
    schema_version: int = SCHEMA_VERSION


class FileRead(_Closed):
    """One byte range of a file; ``content`` is secret-bearing."""

    path: str
    offset: int
    length: int
    content: SecretText
    encoding: Encoding
    binary: bool
    rev: str
    next_offset: int | None = None
    schema_version: int = SCHEMA_VERSION


class FileWriteResult(_Closed):
    """The outcome of an atomic write."""

    path: str
    rev: str
    size: int
    schema_version: int = SCHEMA_VERSION


class RemovedPaths(_Closed):
    """The paths a delete removed (at most 100000 names)."""

    removed: list[str]
    truncated: bool = False
    schema_version: int = SCHEMA_VERSION


class CheckoutRef(_Closed):
    """The ids the door needs for ``workspace.vcs.*``; the fence token is a bearer credential."""

    checkout_id: str
    fence_token: SecretText
    schema_version: int = SCHEMA_VERSION


def decode_content(content: str, encoding: str) -> bytes:
    """Bytes of a write request; a bad base64 text is a refusal, never an echo of the value."""
    if encoding == "utf-8":
        return content.encode("utf-8")
    if encoding == "base64":
        try:
            return base64.b64decode(content, validate=True)
        except ValueError:
            raise ValueError("content is not valid base64") from None
    raise ValueError("encoding must be utf-8 or base64")


class WatchEvent(_Closed):
    """One watch event; content never travels, only a kind and a relative path."""

    seq: int
    kind: WatchKind
    path: str = ""
    digest: str = ""
