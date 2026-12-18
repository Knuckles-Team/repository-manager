"""Terminals under test: a channel host, a client wire that collects frames, and tiny shells."""

from __future__ import annotations

import stat
import struct
import termios
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from glebe_connector import spawn
from glebe_connector.processes.channels import ChannelHost
from glebe_connector.processes.terminal import ShellCatalog

DATA, RESIZE, EXIT, REPLAY_BEGIN, REPLAY_END = 0, 1, 2, 3, 4


def script(directory: Path, name: str, body: str) -> str:
    """An executable shell script under ``directory``."""
    path = directory / name
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def catalog(directory: Path) -> ShellCatalog:
    """Shells for tests: a raw echo (``cat`` on a raw PTY), a talker and a plain ``sh``."""
    return ShellCatalog(
        {
            "shell.default": "/bin/sh",
            "shell.raw": script(directory, "raw.sh", "stty raw -echo\nexec cat"),
            "shell.exit3": script(directory, "exit3.sh", "exit 3"),
            "shell.sig": script(directory, "sig.sh", "kill -TERM $$\nsleep 5"),
        }
    )


def make_host(
    services: Any, directory: Path, clock: Callable[[], float] | None = None
) -> ChannelHost:
    """A channel host whose terminals use the test shells."""
    return ChannelHost(services, clock=clock, shells=catalog(directory))


class Wire:
    """The client end of one channel session: it collects the frames the host delivers."""

    def __init__(self, session: Any) -> None:
        self.session = session
        self.frames: list[Any] = []
        self._lock = threading.Lock()
        session.notify = self._pull

    def _pull(self) -> None:
        taken = self.session.drain()
        with self._lock:
            self.frames.extend(taken)

    def flush(self) -> None:
        self._pull()

    def payloads(self) -> list[bytes]:
        self.flush()
        with self._lock:
            return [bytes(f.payload) for f in self.frames if not f.heartbeat]

    def output(self) -> bytes:
        """The data bytes delivered so far, tags removed."""
        return b"".join(p[1:] for p in self.payloads() if p[:1] == bytes([DATA]))

    def tags(self) -> list[int]:
        return [p[0] for p in self.payloads()]

    def wait_for(self, text: bytes, timeout: float = 8.0) -> bool:
        """Wait until the delivered output holds ``text``."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if text in self.output():
                return True
            time.sleep(0.02)
        return False

    def wait_length(self, size: int, timeout: float = 8.0) -> bool:
        """Wait until at least ``size`` data bytes were delivered."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if len(self.output()) >= size:
                return True
            time.sleep(0.02)
        return False

    def wait_exit(self, timeout: float = 8.0) -> tuple[int, int] | None:
        """The ``(kind, number)`` of the exit frame once it arrives."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            for payload in self.payloads():
                if payload[0] == EXIT:
                    _, kind, number = struct.unpack(">BBi", payload)
                    return kind, number
            time.sleep(0.02)
        return None


def send(session: Any, seq: int, tag: int, body: bytes = b"") -> bool:
    """One client frame with the next sequence number."""
    return bool(session.receive(seq, bytes([tag]) + body))


def resize_frame(cols: int, rows: int) -> bytes:
    return struct.pack(">HH", cols, rows)


def settle(host: ChannelHost, workspace_id: str) -> None:
    """End every terminal and process of a workspace, for fixtures teardown."""
    host.terminals.kill_all(workspace_id, grace=1.0)
    spawn.kill_all(workspace_id, grace=1.0)


def wait_raw(terminal: Any, timeout: float = 5.0) -> None:
    """Wait until the shell of a terminal put its PTY in raw mode."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        lflag = termios.tcgetattr(terminal.process.master_fd)[3]
        if not lflag & (termios.ICANON | termios.ECHO):
            return
        time.sleep(0.01)
    raise AssertionError("the shell never reached raw mode")


def open_terminal(
    channels: ChannelHost, trusted: Any, shell: str = "shell.raw", **kwargs: Any
) -> tuple[Any, Any, Wire]:
    """Open a terminal of the workspace as its owner; a raw shell is waited for until it is raw."""
    session, terminal = channels.open_terminal(
        "alice", "tenant-a", trusted.id, shell_id=shell, **kwargs
    )
    wire = Wire(session)
    if shell == "shell.raw":
        wait_raw(terminal)
    return session, terminal, wire


def attach(channels: ChannelHost, trusted: Any, terminal: Any) -> tuple[Any, Wire]:
    """Open a new channel on an existing terminal."""
    session, again = channels.open_terminal(
        "alice", "tenant-a", trusted.id, terminal_id=terminal.terminal_id
    )
    assert again is terminal
    return session, Wire(session)
