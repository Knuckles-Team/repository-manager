"""Terminal scrollback: a bounded byte ring held in memory and nowhere else.

Terminal bytes may hold any secret the user prints, so this module is the only reader
and writer of them, it keeps them in memory, and it logs nothing about their content.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

LIMIT_BYTES = 1_048_576


@dataclass(frozen=True)
class Snapshot:
    """The retained tail, the byte count dropped before it and the offset live output follows from."""

    data: bytes
    dropped: int
    offset: int


class Scrollback:
    """The last ``limit`` bytes of one terminal's output, addressed by absolute offset."""

    def __init__(self, limit: int = LIMIT_BYTES) -> None:
        self._limit = limit
        self._buffer = bytearray()
        self._total = 0
        self._lock = threading.Lock()

    @property
    def total(self) -> int:
        """The absolute number of bytes ever appended."""
        with self._lock:
            return self._total

    def append(self, data: bytes) -> int:
        """Append ``data``; returns the new absolute total."""
        with self._lock:
            self._buffer.extend(data)
            self._total += len(data)
            overflow = len(self._buffer) - self._limit
            if overflow > 0:
                del self._buffer[:overflow]
            return self._total

    def snapshot_and_subscribe(self) -> Snapshot:
        """The retained tail and the offset after it, taken under one lock.

        Live output read from ``offset`` on has no gap and no repeat against the snapshot.
        """
        with self._lock:
            dropped = self._total - len(self._buffer)
            return Snapshot(bytes(self._buffer), dropped, self._total)

    def read_from(self, offset: int, limit: int) -> tuple[bytes, int]:
        """Up to ``limit`` bytes from ``offset`` and the offset after them.

        An offset that fell out of the ring resumes at the oldest retained byte.
        """
        with self._lock:
            oldest = self._total - len(self._buffer)
            start = max(offset, oldest)
            begin = start - oldest
            chunk = bytes(self._buffer[begin : begin + limit])
            return chunk, start + len(chunk)
