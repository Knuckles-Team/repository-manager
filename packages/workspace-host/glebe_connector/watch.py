"""The ``watch`` channel: coalesced directory events and the overflow rescan.

The session watches only the directories the client lists (at most 256), without
recursion, through the operating-system file notifier. The channel framing,
sequence numbers and replay come from the SDK channel runtime, which calls
``run``, ``on_overflow`` and ``resume``.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
from collections import deque
from collections.abc import AsyncIterator, Iterable

from watchfiles import Change, awatch

from glebe_connector import files
from glebe_connector.confinement import confine
from glebe_connector.errors import CHANNEL_LIMIT, FILE_NOT_FOUND, Refusal
from glebe_connector.ignore import IgnoreMatcher
from glebe_connector.models import WatchEvent, WatchKind
from glebe_connector.settings import Settings

MAX_DIRECTORIES = 256
DEBOUNCE_MS = 50
RING = 1024


def coalesce(
    changes: Iterable[tuple[Change, str]],
) -> list[tuple[WatchKind, str]]:
    """One ``(kind, path)`` per path from one batch of notifier changes."""
    seen: dict[str, set[Change]] = {}
    for change, path in changes:
        seen.setdefault(path, set()).add(change)
    events: list[tuple[WatchKind, str]] = []
    for path in sorted(seen):
        kinds = seen[path]
        if os.path.lexists(path):
            kind: WatchKind = "created" if Change.added in kinds else "modified"
        else:
            kind = "deleted"
        events.append((kind, path))
    return events


class WatchSession:
    """One client's watch over a list of directories of a workspace root."""

    def __init__(
        self,
        root: str,
        directories: list[str],
        settings: Settings,
        ring: int = RING,
    ) -> None:
        if len(directories) > MAX_DIRECTORIES:
            raise Refusal(CHANNEL_LIMIT, f"at most {MAX_DIRECTORIES} directories")
        self.root = os.path.realpath(root)
        self.settings = settings
        self.ignore = IgnoreMatcher(self.root)
        self.directories: dict[str, str] = {}
        for directory in directories:
            with confine(self.root, directory) as res:
                if not res.exists:
                    raise Refusal(FILE_NOT_FOUND, res.rel)
                fd = res.open(os.O_RDONLY | os.O_DIRECTORY)
                try:
                    absolute = os.readlink(f"/proc/self/fd/{fd}")
                finally:
                    os.close(fd)
                self.directories[res.rel if res.name != "." else res.rel] = absolute
        self._seq = 0
        self._ring: deque[WatchEvent] = deque(maxlen=ring)
        self._stop = asyncio.Event()

    def _event(self, kind: WatchKind, path: str = "", digest: str = "") -> WatchEvent:
        self._seq += 1
        event = WatchEvent(seq=self._seq, kind=kind, path=path, digest=digest)
        self._ring.append(event)
        return event

    def stop(self) -> None:
        """End ``run``."""
        self._stop.set()

    def _relative(self, absolute: str) -> str:
        return os.path.relpath(absolute, self.root)

    def _admit(self, kind: WatchKind, absolute: str) -> WatchEvent | None:
        rel = self._relative(absolute)
        if rel.startswith("..") or self.ignore.ignored(rel, os.path.isdir(absolute)):
            return None
        return self._event(kind, rel)

    async def run(self) -> AsyncIterator[WatchEvent]:
        """Yield one coalesced event per changed path; an overflow yields the rescan."""
        async for batch in awatch(
            *self.directories.values(),
            debounce=DEBOUNCE_MS,
            step=DEBOUNCE_MS,
            recursive=False,
            stop_event=self._stop,
            yield_on_timeout=False,
        ):
            if len(batch) > self.settings.watch_queue:
                for event in self.on_overflow():
                    yield event
                continue
            for kind, absolute in coalesce(batch):
                admitted = self._admit(kind, absolute)
                if admitted is not None:
                    yield admitted

    def on_overflow(self) -> list[WatchEvent]:
        """Drop the queue: one ``overflow`` event, then one ``rescan`` per watched directory."""
        return [self._event("overflow"), *self.rescan()]

    def rescan(self) -> list[WatchEvent]:
        """One ``rescan`` event per watched directory with its listing digest."""
        return [
            self._event("rescan", rel, self._digest(rel)) for rel in self.directories
        ]

    def resume(self, last_seq: int) -> list[WatchEvent]:
        """The events after ``last_seq``, or the rescan when the ring no longer holds them."""
        if last_seq >= self._seq:
            return []
        oldest = self._ring[0].seq if self._ring else self._seq + 1
        if last_seq + 1 < oldest:
            return self.rescan()
        return [e for e in self._ring if e.seq > last_seq]

    def _digest(self, directory: str) -> str:
        lines: list[str] = []
        cursor = None
        while True:
            page = files.list_page(self.root, directory, cursor, self.settings)
            lines.extend(f"{e.name}:{e.rev}" for e in page.entries)
            cursor = page.next_cursor
            if cursor is None:
                break
        return hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()
