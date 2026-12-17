"""The checkout lease seam: the host's only door to the repository manager.

The host never runs ``git`` for a worktree. It calls the manager tool
``rm_workspace_checkout`` (``allocate``, ``heartbeat``, ``release``) through the SDK
MCP transport, as a tool call and never as an import.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from glebe_connector.errors import (
    PATH_ESCAPE,
    WORKSPACE_FORBIDDEN,
    WORKSPACE_LOCATION_UNREACHABLE,
    WORKSPACE_NOT_FOUND,
    WORKSPACE_STATE_ILLEGAL,
    Refusal,
)

TOOL = "rm_workspace_checkout"
_LOG = logging.getLogger(__name__)
_MANAGER_CODES = frozenset(
    {
        WORKSPACE_STATE_ILLEGAL,
        WORKSPACE_FORBIDDEN,
        WORKSPACE_NOT_FOUND,
        PATH_ESCAPE,
        WORKSPACE_LOCATION_UNREACHABLE,
        "LANE_QUOTA_EXCEEDED",
    }
)
_CODE = re.compile(r"\b([A-Z][A-Z_]{4,})\b")


def fence_digest(token: str) -> str:
    """The only form of a fence token a log or trace may carry: 8 hex characters."""
    return hashlib.sha256(token.encode()).hexdigest()[:8]


class CheckoutTransport(Protocol):
    """Calls one manager tool and returns its decoded answer."""

    def call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]: ...


@dataclass(frozen=True)
class Checkout:
    """What ``allocate`` returns; ``fence_token`` is a bearer credential."""

    checkout_id: str
    path: str
    branch: str
    fence_token: str
    lease_expires_at: str

    def __repr__(self) -> str:
        return (
            f"Checkout(checkout_id={self.checkout_id!r}, "
            f"fence={fence_digest(self.fence_token)})"
        )


class CircuitBreaker:
    """Opens after ``threshold`` consecutive failures and stays open for ``cooldown`` seconds."""

    def __init__(
        self,
        threshold: int = 5,
        cooldown: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.threshold = threshold
        self.cooldown = cooldown
        self.clock = clock
        self.failures = 0
        self.opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        if self.opened_at is None:
            return False
        if self.clock() - self.opened_at >= self.cooldown:
            self.opened_at = None
            self.failures = self.threshold - 1
            return False
        return True

    def success(self) -> None:
        self.failures = 0
        self.opened_at = None

    def failure(self) -> None:
        self.failures += 1
        if self.failures >= self.threshold:
            self.opened_at = self.clock()


class CheckoutPort:
    """The host side of ``rm_workspace_checkout``."""

    def __init__(
        self, transport: CheckoutTransport, breaker: CircuitBreaker | None = None
    ) -> None:
        self.transport = transport
        self.breaker = breaker or CircuitBreaker()

    def _call(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.breaker.is_open:
            raise Refusal(
                WORKSPACE_LOCATION_UNREACHABLE, "the repository manager is unreachable"
            )
        try:
            answer = self.transport.call(TOOL, arguments)
        except Refusal as refusal:
            self.breaker.success()
            raise refusal
        except Exception as error:
            code = _manager_code(error)
            if code is not None:
                self.breaker.success()
                raise Refusal(code, "the repository manager refused the call") from None
            self.breaker.failure()
            raise Refusal(
                WORKSPACE_LOCATION_UNREACHABLE, "the repository manager is unreachable"
            ) from None
        self.breaker.success()
        return answer

    def allocate(
        self,
        tenant: str,
        principal: str,
        repository: str,
        branch: str,
        base: str,
        location: str,
        lease_ttl_s: int,
        idempotency_key: str,
    ) -> Checkout:
        """Lease one worktree; a retry with the same key returns the same record."""
        answer = self._call(
            {
                "action": "allocate",
                "tenant": tenant,
                "principal": principal,
                "repository": repository,
                "branch": branch,
                "base": base,
                "location": location,
                "lease_ttl_s": lease_ttl_s,
                "idempotency_key": idempotency_key,
            }
        )
        checkout = Checkout(
            checkout_id=str(answer["checkout_id"]),
            path=str(answer["path"]),
            branch=str(answer.get("branch", branch)),
            fence_token=str(answer["fence_token"]),
            lease_expires_at=str(answer.get("lease_expires_at", "")),
        )
        _LOG.info(
            "checkout allocated id=%s fence=%s",
            checkout.checkout_id,
            fence_digest(checkout.fence_token),
        )
        return checkout

    def heartbeat(self, checkout_id: str, fence_token: str) -> str:
        """Extend the lease; returns the new expiry."""
        answer = self._call(
            {
                "action": "heartbeat",
                "checkout_id": checkout_id,
                "fence_token": fence_token,
            }
        )
        return str(answer.get("lease_expires_at", ""))

    def release(self, checkout_id: str, fence_token: str) -> dict[str, Any]:
        """Release the checkout; an unmerged or dirty one stays and returns its anchor."""
        return self._call(
            {
                "action": "release",
                "checkout_id": checkout_id,
                "fence_token": fence_token,
            }
        )


class LeaseKeeper:
    """Sends a heartbeat for each open workspace before its lease expires."""

    def __init__(self, port: CheckoutPort, interval_s: float) -> None:
        self.port = port
        self.interval_s = interval_s
        self._stops: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def start(self, workspace_id: str, checkout_id: str, fence_token: str) -> None:
        """Begin heartbeating; a second start for the same workspace replaces the first."""
        stop = threading.Event()
        with self._lock:
            previous = self._stops.pop(workspace_id, None)
            self._stops[workspace_id] = stop
        if previous is not None:
            previous.set()
        threading.Thread(
            target=self._loop,
            args=(stop, checkout_id, fence_token),
            name=f"lease-{workspace_id}",
            daemon=True,
        ).start()

    def stop(self, workspace_id: str) -> None:
        """Stop heartbeating (the workspace is closing or stopped)."""
        with self._lock:
            stop = self._stops.pop(workspace_id, None)
        if stop is not None:
            stop.set()

    def active(self) -> list[str]:
        """The workspace ids that are being kept alive."""
        with self._lock:
            return sorted(self._stops)

    def _loop(self, stop: threading.Event, checkout_id: str, fence_token: str) -> None:
        while not stop.wait(self.interval_s):
            try:
                self.port.heartbeat(checkout_id, fence_token)
            except Refusal as refusal:
                _LOG.warning(
                    "heartbeat refused id=%s code=%s", checkout_id, refusal.code
                )


def _manager_code(error: BaseException) -> str | None:
    """A closed refusal code in the error chain, or ``None`` for a transport failure."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for match in _CODE.finditer(str(current)):
            if match.group(1) in _MANAGER_CODES:
                return match.group(1)
        current = current.__cause__ or current.__context__
    return None


class McpCheckoutTransport:
    """The production binding: the SDK MCP client against the manager endpoint."""

    def __init__(
        self, url: str, bearer_token: str | None = None, timeout_s: float = 60.0
    ) -> None:
        self.url = url
        self.bearer_token = bearer_token or ""
        self.timeout_s = timeout_s

    def call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Call from a worker thread; the SDK runs synchronous client methods in one."""
        return asyncio.run(self._call(tool, arguments))

    async def _call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        from scion_sdk.ports.session import TransportEndpoint
        from scion_sdk.transports.mcp import McpTransport

        endpoint = TransportEndpoint(
            url=self.url, timeout_seconds=self.timeout_s, bearer_token=self.bearer_token
        )
        async with McpTransport().session(endpoint) as session:
            answer = await session.call_tool(tool, arguments)
        if not isinstance(answer, dict):
            raise RuntimeError("the repository manager answered with a non-record")
        return answer
