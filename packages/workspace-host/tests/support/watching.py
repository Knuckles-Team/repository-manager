"""Run a watch session in the background and wait for its events."""

from __future__ import annotations

import asyncio
import hashlib
import time
from pathlib import Path

from glebe_connector.models import WatchEvent
from glebe_connector.settings import Settings
from glebe_connector.watch import WatchSession


class Collector:
    """Collects the events of one session until stopped."""

    def __init__(self, session: WatchSession) -> None:
        self.session = session
        self.events: list[WatchEvent] = []
        self._task: asyncio.Task[None] | None = None

    async def _pump(self) -> None:
        async for event in self.session.run():
            self.events.append(event)

    async def start(self, probe_dir: Path) -> None:
        """Start and wait until the notifier is live (a probe file in ``probe_dir`` is seen)."""
        self._task = asyncio.create_task(self._pump())
        deadline = time.monotonic() + 10
        number = 0
        while time.monotonic() < deadline:
            number += 1
            (probe_dir / f"probe-{number}.tmp").write_text("p")
            await asyncio.sleep(0.15)
            if any(e.path.endswith(".tmp") for e in self.events):
                await asyncio.sleep(0.2)
                self.events.clear()
                for leftover in probe_dir.glob("probe-*.tmp"):
                    leftover.unlink()
                await asyncio.sleep(0.4)
                self.events.clear()
                return
        raise AssertionError("the notifier never became live")

    async def wait_for(self, predicate, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate(self.events):
                return
            await asyncio.sleep(0.05)
        raise AssertionError(f"timed out; events: {self.events}")

    async def stop(self) -> None:
        self.session.stop()
        if self._task is not None:
            await asyncio.wait_for(self._task, timeout=10)


def make_session(root, directories, queue=10000, ring=1024):
    """A session over ``root`` with the given queue limit and replay ring."""
    settings = Settings(tenant="t", location="local", state_dir=root, watch_queue=queue)
    return WatchSession(str(root), directories, settings, ring=ring)


def listing_digest(directory, known: dict[str, bytes], default: bytes) -> str:
    """The SHA-256 of the sorted ``name:rev`` lines of a directory of regular files."""
    lines = []
    for entry in sorted(directory.iterdir()):
        content = known.get(entry.name, default)
        lines.append(f"{entry.name}:{hashlib.sha256(content).hexdigest()}")
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()
