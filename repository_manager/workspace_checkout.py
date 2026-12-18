"""Workspace checkouts for the IDE host (RM-GOVERNANCE-R040.1).

A thin composition of the lane registry (branch allocation, fencing, quota) and the
worktree manager (the isolated checkout and its containment proof). It adds no second
lane authority and no git call of its own. One tenant root holds every checkout of a
tenant, and the setting ``WORKSPACE_LOCATION_KIND`` names the one location kind this
manager serves.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scion_sdk.config import setting

from repository_manager.lane_record import LaneLifecycleState, LaneRecord
from repository_manager.workspace_refusal import (
    INVALID_ARGUMENT,
    LANE_QUOTA_EXCEEDED,
    PATH_ESCAPE,
    WORKSPACE_FORBIDDEN,
    WORKSPACE_LOCATION_UNREACHABLE,
    WORKSPACE_NOT_FOUND,
    WORKSPACE_STATE_ILLEGAL,
    WorkspaceRefusal,
)
from repository_manager.worktree import WorktreeManager

LOCATIONS = ("local", "remote", "container", "cloud")
TTL_MIN, TTL_MAX, TTL_DEFAULT = 60, 86_400, 3_600
KEY_MAX = 128
SESSION_PREFIX = "workspace:"

_SAFE_TENANT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_REGISTRY_REFUSALS = {
    "LaneConflictError": WORKSPACE_STATE_ILLEGAL,
    "LaneTransitionError": WORKSPACE_STATE_ILLEGAL,
    "LaneQuotaError": LANE_QUOTA_EXCEEDED,
    "LaneAuthorizationError": WORKSPACE_FORBIDDEN,
    "StaleLaneFence": WORKSPACE_FORBIDDEN,
}


def fence_digest(token: str) -> str:
    """The only form of a fence token a log or trace may carry: 8 hex characters."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:8]


@dataclass(frozen=True)
class CheckoutSettings:
    """The location kind this manager serves and the root of every tenant."""

    location_kind: str
    tenant_root: str

    @classmethod
    def from_env(cls) -> CheckoutSettings:
        """Read ``WORKSPACE_LOCATION_KIND`` and ``WORKSPACE_TENANT_ROOT``."""
        kind = str(setting("WORKSPACE_LOCATION_KIND", "local"))
        if kind not in LOCATIONS:
            raise ValueError(f"WORKSPACE_LOCATION_KIND must be one of {LOCATIONS}")
        default = Path.home() / ".local" / "state" / "repository-manager" / "workspaces"
        root = str(setting("WORKSPACE_TENANT_ROOT", str(default)))
        return cls(kind, os.path.abspath(os.path.expanduser(root)))


@dataclass(frozen=True)
class AllocateRequest:
    """The inputs of one ``allocate`` call."""

    tenant: str
    principal: str
    repository: str
    branch: str
    base: str
    location: str
    lease_ttl_s: int
    idempotency_key: str


def _require(condition: bool, code: str, detail: str) -> None:
    if not condition:
        raise WorkspaceRefusal(code, detail)


def _validate(request: AllocateRequest, settings: CheckoutSettings) -> None:
    _require(
        bool(_SAFE_TENANT.match(request.tenant)),
        PATH_ESCAPE,
        "the tenant is not a safe path component",
    )
    for name in ("principal", "repository", "branch", "idempotency_key"):
        _require(bool(getattr(request, name)), INVALID_ARGUMENT, f"{name} is required")
    _require(
        len(request.idempotency_key) <= KEY_MAX,
        INVALID_ARGUMENT,
        f"idempotency_key holds at most {KEY_MAX} characters",
    )
    _require(
        TTL_MIN <= request.lease_ttl_s <= TTL_MAX,
        INVALID_ARGUMENT,
        f"lease_ttl_s is in [{TTL_MIN}, {TTL_MAX}]",
    )
    _require(
        request.location == settings.location_kind,
        WORKSPACE_LOCATION_UNREACHABLE,
        "this manager does not serve the location kind",
    )


def _refusal_from(result: dict[str, Any]) -> WorkspaceRefusal:
    """Map a registry or worktree failure onto one closed code."""
    code = _REGISTRY_REFUSALS.get(str(result.get("error_type", "")))
    if code is not None:
        return WorkspaceRefusal(code, str(result.get("error", ""))[:200])
    nested = result.get("result")
    if isinstance(nested, dict) and nested.get("error"):
        return WorkspaceRefusal(WORKSPACE_STATE_ILLEGAL, str(nested["error"])[:200])
    return WorkspaceRefusal(
        WORKSPACE_STATE_ILLEGAL, str(result.get("error") or "allocation failed")[:200]
    )


class WorkspaceCheckouts:
    """Allocate, lease and release the checkouts of workspace hosts."""

    def __init__(
        self,
        git: Any,
        registry: Any,
        settings: CheckoutSettings | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.git = git
        self.registry = registry
        self.settings = settings or CheckoutSettings.from_env()
        self._clock = clock or (lambda: datetime.now(UTC))
        self._paths: dict[str, dict[str, Any]] = {}

    # -- helpers -----------------------------------------------------------------
    def _worktrees(self, tenant: str) -> WorktreeManager:
        root = os.path.join(self.settings.tenant_root, tenant)
        return WorktreeManager(self.git, self.registry, worktree_root=root)

    @staticmethod
    def _request_key(request: AllocateRequest) -> str:
        material = "\0".join(
            (request.tenant, request.principal, request.idempotency_key)
        )
        return "ws:" + hashlib.sha256(material.encode("utf-8")).hexdigest()

    def _lane(
        self, checkout_id: str, fence_token: str, tenant: str | None = None
    ) -> LaneRecord:
        """The lane of ``checkout_id`` once the fence token proves its owner."""
        record = self.registry.get(checkout_id)
        foreign = tenant is not None and (
            record is not None and record.session_id != f"{SESSION_PREFIX}{tenant}"
        )
        if record is None or foreign or not _is_workspace(record):
            raise WorkspaceRefusal(WORKSPACE_NOT_FOUND, "no such checkout")
        if not hmac.compare_digest(record.fence, fence_token or ""):
            raise WorkspaceRefusal(
                WORKSPACE_FORBIDDEN, "the fence token does not match"
            )
        return record

    def _existing(self, request: AllocateRequest) -> LaneRecord | None:
        key = self._request_key(request)
        for record in self.registry.list_records():
            if record.request_key == key and record.branch == request.branch:
                return record
        return None

    def _answer(self, record: LaneRecord, extra: dict[str, Any]) -> dict[str, Any]:
        if "checkout" in extra:
            self._paths[record.lane_id] = extra["checkout"]
        return {
            "checkout_id": record.lane_id,
            "path": record.worktree_path,
            "branch": record.branch,
            "fence_token": record.fence,
            "lease_expires_at": record.expires_at.isoformat(),
            "checkout": self._paths.get(
                record.lane_id,
                {"path": "plain", "reason": "existing", "fallback": False},
            ),
        }

    # -- actions -----------------------------------------------------------------
    def allocate(self, request: AllocateRequest) -> dict[str, Any]:
        """Lease one isolated checkout; a repeat with the same key returns the same record."""
        _validate(request, self.settings)
        again = self._existing(request)
        if again is not None and again.owner_id == request.principal:
            return self._answer(again, {})
        manager = self._worktrees(request.tenant)
        result = manager.allocate(
            request.repository,
            request.branch,
            base=request.base or "main",
            owner_id=request.principal,
            session_id=f"{SESSION_PREFIX}{request.tenant}",
            idempotency_key=self._request_key(request),
            ttl_seconds=request.lease_ttl_s,
            registry=self.registry,
        )
        if not result.get("ok"):
            raise _refusal_from(result)
        record = self.registry.require(result["lane_id"])
        self._contain(request.tenant, record)
        return self._answer(record, result)

    def _contain(self, tenant: str, record: LaneRecord) -> None:
        root = os.path.realpath(os.path.join(self.settings.tenant_root, tenant))
        path = os.path.realpath(record.worktree_path)
        if os.path.commonpath((root, path)) != root:
            raise WorkspaceRefusal(PATH_ESCAPE, "the checkout leaves the tenant root")

    def _settle(self, record: LaneRecord) -> LaneRecord:
        """Fire ``Expire`` when the deadline of a live lane has passed, and return the lane as stored."""
        lapsed = record.state in _LIVE and self._clock() >= record.expires_at
        if not lapsed:
            return record
        return self.registry.expire(
            record.lane_id, owner_id=record.owner_id or "", fence=record.fence
        )

    def expire_due(self) -> tuple[str, ...]:
        """Expire every workspace lane whose deadline has passed; the ids that expired."""
        due = []
        for record in self.registry.list_records():
            if _is_workspace(record) and self._settle(record).state is not record.state:
                due.append(record.lane_id)
        return tuple(due)

    def require_live(
        self, checkout_id: str, fence_token: str, tenant: str | None = None
    ) -> LaneRecord:
        """The one admission point of a write: Active, the fence of the lane, before the expiry."""
        record = self._settle(self._lane(checkout_id, fence_token, tenant))
        if record.state is not LaneLifecycleState.ACTIVE:
            raise WorkspaceRefusal(
                WORKSPACE_STATE_ILLEGAL, f"the lease is {record.state.value}"
            )
        return record

    def heartbeat(
        self, checkout_id: str, fence_token: str, tenant: str | None = None
    ) -> dict[str, Any]:
        """Extend the lease of a checkout."""
        record = self._settle(self._lane(checkout_id, fence_token, tenant))
        try:
            updated = self.registry.heartbeat(
                checkout_id, owner_id=record.owner_id or "", fence=fence_token
            )
        except Exception as error:
            code = _REGISTRY_REFUSALS.get(type(error).__name__, WORKSPACE_STATE_ILLEGAL)
            raise WorkspaceRefusal(code, str(error)[:200]) from None
        return {"lease_expires_at": updated.expires_at.isoformat()}

    def release(
        self, checkout_id: str, fence_token: str, tenant: str | None = None
    ) -> dict[str, Any]:
        """Release a checkout: a clean one whose commits are all in the base is removed; any other stays."""
        record = self._settle(self._lane(checkout_id, fence_token, tenant))
        if record.state not in _LIVE:
            raise WorkspaceRefusal(
                WORKSPACE_STATE_ILLEGAL, f"the lease is {record.state.value}"
            )
        manager = self._worktrees(_tenant_of(record))
        row = self._audit_row(manager, record)
        if row is None or not _nothing_to_lose(row):
            return {"removed": False, "recovery_anchor": self._anchor(record)}
        self.registry.finish(
            checkout_id, owner_id=record.owner_id or "", fence=fence_token
        )
        removed = manager.remove(
            record.repository_path,
            record.branch,
            delete_branch=True,
            base=row.get("base", "main"),
        )
        if not removed.get("ok"):
            return {"removed": False, "recovery_anchor": self._anchor(record)}
        answer: dict[str, Any] = {"removed": True}
        if removed.get("branch_anchor"):
            answer["recovery_anchor"] = removed["branch_anchor"]
        return answer

    @staticmethod
    def _audit_row(
        manager: WorktreeManager, record: LaneRecord
    ) -> dict[str, Any] | None:
        base = "main"
        audit = manager.audit(repo=record.repository_path, base=base)
        path = os.path.realpath(record.worktree_path)
        for row in audit.get("worktrees", []):
            if os.path.realpath(str(row.get("path", ""))) == path:
                return {**row, "base": base}
        return None

    @staticmethod
    def _anchor(record: LaneRecord) -> str:
        """The place the unreleased work stays: the branch and its checkout path."""
        return f"refs/heads/{record.branch} at {record.worktree_path}"


def _nothing_to_lose(row: dict[str, Any]) -> bool:
    """Clean, and every commit of the branch is already in the base."""
    if row.get("dirty"):
        return False
    return bool(row.get("merged") or row.get("at_base")) and not row.get("ahead")


#: The live lane states: a lease in one of them keeps its branch and its files.
_LIVE = frozenset(
    {
        LaneLifecycleState.ALLOCATING,
        LaneLifecycleState.ACTIVE,
        LaneLifecycleState.SUBMITTED,
    }
)


def _is_workspace(record: LaneRecord) -> bool:
    return str(record.session_id or "").startswith(SESSION_PREFIX)


def _tenant_of(record: LaneRecord) -> str:
    return str(record.session_id or "").removeprefix(SESSION_PREFIX)
