"""Terminals: PTY shells in a workspace, each one an explicit state machine.

A ``Terminal`` stores one state, ``Terminal.state``, and changes it only through
``Terminal.apply``, which calls the one transition function of ``machines``. The
``TerminalManager`` posts events: the channel handler, the exit watcher and the kill
call each end in ``apply``. Output goes to a bounded in-memory scrollback and from
there to the attached channel session, so a reattach has no gap and no repeat.
"""

from __future__ import annotations

import fcntl
import logging
import os
import select
import signal
import struct
import termios
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from glebe_connector import environment, spawn
from glebe_connector.errors import (
    CHANNEL_LIMIT,
    CHANNEL_RESUME_EXPIRED,
    TERMINAL_FRAME_INVALID,
    TERMINAL_LIMIT,
    TERMINAL_STATE_ILLEGAL,
    TOOL_NOT_ADMITTED,
    Refusal,
)
from glebe_connector.models import StoredWorkspace
from glebe_connector.processes import identity as who
from glebe_connector.processes.launcher import Launcher
from glebe_connector.processes.machines import (
    INITIAL,
    TerminalEvent,
    TerminalState,
    transition,
)
from glebe_connector.processes.scrollback import Scrollback
from glebe_connector.services import Services

_LOG = logging.getLogger(__name__)

TAG_DATA, TAG_RESIZE, TAG_EXIT, TAG_REPLAY_BEGIN, TAG_REPLAY_END = 0, 1, 2, 3, 4
MAX_DATA = 65535
CHUNK = 16384
PAUSE_BACKLOG = 262_144
COLS = (1, 1000)
ROWS = (1, 500)
DEFAULT_SHELL = "shell.default"
ACTIVE = (TerminalState.STARTING, TerminalState.RUNNING, TerminalState.DETACHED)
_WRITE_WAIT_S = 5.0


@dataclass(frozen=True)
class ExitStatus:
    """How a terminal process ended: an exit code or a signal name, never both."""

    code: int | None = None
    signal: str | None = None

    @classmethod
    def of(cls, returncode: int) -> ExitStatus:
        """The status of a ``Popen`` return code (negative: ended by that signal)."""
        if returncode >= 0:
            return cls(code=returncode)
        try:
            return cls(signal=signal.Signals(-returncode).name)
        except ValueError:
            return cls(signal=f"SIG{-returncode}")

    def frame(self) -> bytes:
        """The exit frame: tag, one byte kind (0 code, 1 signal) and a signed 32-bit number."""
        if self.signal is None:
            return struct.pack(">BBi", TAG_EXIT, 0, self.code or 0)
        number = getattr(signal.Signals, self.signal, None)
        return struct.pack(">BBi", TAG_EXIT, 1, int(number or 0))


class Terminal:
    """One shell session. ``state`` is the only lifecycle field and ``apply`` the only writer."""

    def __init__(
        self,
        terminal_id: str,
        workspace: StoredWorkspace,
        shell_id: str,
        cols: int,
        rows: int,
    ) -> None:
        self.terminal_id = terminal_id
        self.workspace_id = workspace.id
        self.tenant = workspace.tenant
        self.principal = workspace.principal
        self.shell_id = shell_id
        self.cols = cols
        self.rows = rows
        self.state = INITIAL
        self.exit: ExitStatus | None = None
        self.env_names: tuple[str, ...] = ()
        self.process: spawn.SpawnedProcess | None = None
        self.reader: threading.Thread | None = None
        self.session: Any = None
        self.cursor = 0
        self.exit_delivered = False
        self.replay_due = False
        self.mark = 0.0
        self.scrollback = Scrollback()
        self.lock = threading.RLock()
        self.delivery = threading.RLock()

    def apply(self, event: TerminalEvent) -> TerminalState:
        """Take one event through the transition function; an event with no edge refuses and changes nothing."""
        with self.lock:
            self.state = transition(self.state, event)
            return self.state

    def record_exit(self, status: ExitStatus) -> bool:
        """Record the exit status once; a second call changes nothing."""
        with self.lock:
            if self.exit is not None:
                return False
            self.exit = status
            return True

    def describe(self) -> dict[str, Any]:
        """The record a caller may see: variable names, never values, and no output."""
        with self.lock:
            return {
                "terminal_id": self.terminal_id,
                "workspace_id": self.workspace_id,
                "shell_id": self.shell_id,
                "state": self.state.value,
                "cols": self.cols,
                "rows": self.rows,
                "env_names": list(self.env_names),
                "exit": None
                if self.exit is None
                else {"code": self.exit.code, "signal": self.exit.signal},
            }


@dataclass
class ShellCatalog:
    """The admitted shells by id; ``shell.default`` is the host's own shell."""

    entries: dict[str, str] = field(default_factory=dict)

    @classmethod
    def build(cls, host_env: Mapping[str, str]) -> ShellCatalog:
        """The built-in entries: the host shell, ``sh`` and ``bash`` where they exist."""
        default = host_env.get("SHELL", "")
        if not (os.path.isabs(default) and os.access(default, os.X_OK)):
            default = "/bin/sh"
        entries = {DEFAULT_SHELL: default, "shell.sh": "/bin/sh"}
        if os.access("/bin/bash", os.X_OK):
            entries["shell.bash"] = "/bin/bash"
        return cls(entries)

    def argv(self, shell_id: str) -> tuple[str, ...]:
        """The argv of an admitted shell, or ``TOOL_NOT_ADMITTED``."""
        try:
            return (self.entries[shell_id or DEFAULT_SHELL],)
        except KeyError:
            raise Refusal(
                TOOL_NOT_ADMITTED, f"{shell_id} is not an admitted shell"
            ) from None


def _in_range(value: int, bounds: tuple[int, int]) -> bool:
    return bounds[0] <= value <= bounds[1]


def check_window(cols: int, rows: int) -> None:
    """Refuse a window size outside the limits."""
    if not (_in_range(cols, COLS) and _in_range(rows, ROWS)):
        raise Refusal(TERMINAL_FRAME_INVALID, "the window size is out of range")


def set_window(fd: int, cols: int, rows: int) -> None:
    """Set the window size of a PTY master; out-of-range sizes refuse."""
    check_window(cols, rows)
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))


class TerminalManager:
    """Open, feed, reattach and end the terminals of a host."""

    def __init__(
        self,
        services: Services,
        clock: Callable[[], float] = time.monotonic,
        shells: ShellCatalog | None = None,
    ) -> None:
        self.services = services
        self.launcher = Launcher(services)
        self.shells = shells or ShellCatalog.build(services.host_env)
        self._clock = clock
        self._terminals: dict[str, Terminal] = {}
        self._lock = threading.Lock()

    # -- lookup ---------------------------------------------------------------
    def get(self, terminal_id: str) -> Terminal | None:
        """The terminal with ``terminal_id``, or ``None``."""
        with self._lock:
            return self._terminals.get(terminal_id)

    def active(self, workspace_id: str) -> list[Terminal]:
        """The terminals of a workspace that are Starting, Running or Detached."""
        with self._lock:
            return [
                t
                for t in self._terminals.values()
                if t.workspace_id == workspace_id and t.state in ACTIVE
            ]

    def _register(self, terminal: Terminal) -> None:
        with self._lock:
            live = [
                t
                for t in self._terminals.values()
                if t.workspace_id == terminal.workspace_id and t.state in ACTIVE
            ]
            if len(live) >= self.services.settings.max_terminals:
                raise Refusal(
                    TERMINAL_LIMIT,
                    f"a workspace holds at most {self.services.settings.max_terminals} terminals",
                )
            self._terminals[terminal.terminal_id] = terminal

    # -- open ----------------------------------------------------------------
    def open(
        self,
        identity: who.Identity,
        workspace_id: str,
        session: Any,
        shell_id: str = "",
        cols: int = 80,
        rows: int = 24,
    ) -> Terminal:
        """Start a shell in the workspace and bind ``session`` to its output."""
        workspace = who.workspace_of(self.services, workspace_id, identity)
        argv = self.shells.argv(shell_id)
        check_window(cols, rows)
        terminal = Terminal(
            uuid.uuid4().hex, workspace, shell_id or DEFAULT_SHELL, cols, rows
        )
        self._register(terminal)
        terminal.session = session
        try:
            self._start(terminal, workspace, argv)
        except Refusal:
            self._failed(terminal)
            raise
        return terminal

    def _spec(
        self, terminal: Terminal, workspace: StoredWorkspace, argv: tuple[str, ...]
    ) -> spawn.StartSpec:
        names = tuple(environment.variables(self.services, workspace))
        terminal.env_names = names
        return spawn.StartSpec(
            kind="terminal",
            argv=argv,
            env_names=names,
            pty=True,
            env={"TERM": "xterm-256color", "COLORTERM": "truecolor"},
        )

    def _start(
        self, terminal: Terminal, workspace: StoredWorkspace, argv: tuple[str, ...]
    ) -> None:
        spec = self._spec(terminal, workspace, argv)
        handle = self.launcher.start(workspace, spec)
        terminal.process = handle
        assert handle.master_fd is not None
        os.set_blocking(handle.master_fd, False)
        set_window(handle.master_fd, terminal.cols, terminal.rows)
        try:
            terminal.apply(TerminalEvent.STARTED)
        except Refusal:
            handle.kill()  # a Kill arrived while the process was starting
        terminal.reader = threading.Thread(
            target=self._read, args=(terminal,), daemon=True
        )
        terminal.reader.start()
        threading.Thread(
            target=self._watch, args=(terminal, workspace, spec), daemon=True
        ).start()

    def _failed(self, terminal: Terminal) -> None:
        terminal.apply(TerminalEvent.SPAWN_FAILED)
        with self._lock:
            self._terminals.pop(terminal.terminal_id, None)

    # -- output ----------------------------------------------------------------
    def _read(self, terminal: Terminal) -> None:
        """Move PTY output into the scrollback and on to the session until the PTY closes."""
        process = terminal.process
        assert process is not None and process.master_fd is not None
        fd = process.master_fd
        while True:
            if self._congested(terminal):
                time.sleep(0.005)
                self.deliver(terminal)
                continue
            try:
                ready, _, _ = select.select([fd], [], [], 0.1)
                data = os.read(fd, CHUNK) if ready else None
            except (BlockingIOError, InterruptedError):
                continue
            except (OSError, ValueError):
                break
            if data == b"":
                break
            if data:
                terminal.scrollback.append(data)
            self.deliver(terminal)

    @staticmethod
    def _congested(terminal: Terminal) -> bool:
        return terminal.session is not None and (
            terminal.scrollback.total - terminal.cursor >= PAUSE_BACKLOG
        )

    def deliver(self, terminal: Terminal) -> None:
        """Send the scrollback bytes after the cursor to the bound session, in order."""
        with terminal.delivery:
            session = terminal.session
            while session is not None and not terminal.replay_due:
                chunk, after = terminal.scrollback.read_from(terminal.cursor, CHUNK)
                if not chunk:
                    self._deliver_exit(terminal, session)
                    return
                if not self._send(session, bytes([TAG_DATA]) + chunk):
                    return
                terminal.cursor = after

    def _deliver_exit(self, terminal: Terminal, session: Any) -> None:
        """Send the exit frame once, after the last output byte, when the process has ended."""
        status = terminal.exit
        if status is None or terminal.exit_delivered:
            return
        if terminal.state in (TerminalState.EXITED, TerminalState.KILLED):
            terminal.exit_delivered = self._send(session, status.frame())

    @staticmethod
    def _send(session: Any, payload: bytes) -> bool:
        try:
            session.send(payload)
        except (
            Exception
        ) as error:  # a full queue or a closed session; the ring keeps the bytes
            _LOG.debug("terminal delivery paused: %s", type(error).__name__)
            return False
        return True

    # -- exit ------------------------------------------------------------------
    def _watch(
        self, terminal: Terminal, workspace: StoredWorkspace, spec: spawn.StartSpec
    ) -> None:
        process = terminal.process
        assert process is not None
        code = process.process.wait()
        if terminal.reader is not None:
            terminal.reader.join(timeout=2.0)  # the reader takes the last output
        status = ExitStatus.of(code)
        terminal.record_exit(status)
        try:
            terminal.apply(TerminalEvent.PROCESS_EXITED)
        except Refusal:
            _LOG.debug("exit of a terminal that is already %s", terminal.state)
        terminal.mark = self._clock()
        self.deliver(terminal)
        self.launcher.finished(workspace, spec, status.code)
        spawn.release(process)

    # -- attach ----------------------------------------------------------------
    def attach(
        self,
        identity: who.Identity,
        terminal_id: str,
        session: Any,
        replay: bool = True,
        start: bool = True,
    ) -> Terminal:
        """Bind a session to an existing terminal; a Detached one moves to Running.

        ``start`` begins delivery now; a session that is still opening passes ``False``
        and the host calls ``activate`` once the session is Open.
        """
        terminal = self.get(terminal_id)
        if terminal is None or terminal.tenant != identity.tenant:
            raise Refusal(CHANNEL_RESUME_EXPIRED, "no such terminal")
        who.require_owner(terminal.principal, identity)
        with terminal.lock:
            self._check_attachable(terminal)
            if terminal.state is TerminalState.DETACHED:
                terminal.apply(TerminalEvent.CLIENT_ATTACHED)
            with terminal.delivery:
                terminal.session = session
                terminal.replay_due = replay
        if start:
            self.activate(terminal)
        return terminal

    def activate(self, terminal: Terminal) -> None:
        """Start delivery to a session that is Open now: the replay first when one is due, then live output."""
        with terminal.delivery:
            session = terminal.session
            if session is not None and terminal.replay_due:
                terminal.replay_due = not self._replay(terminal, session)
        self.deliver(terminal)

    def _check_attachable(self, terminal: Terminal) -> None:
        state = terminal.state
        if state is TerminalState.RUNNING and terminal.session is not None:
            raise Refusal(CHANNEL_LIMIT, "the terminal already has an attached client")
        expired = state is TerminalState.KILLED or (
            state is TerminalState.EXITED
            and self._clock() - terminal.mark
            >= self.services.settings.terminal_retain_s
        )
        if expired or state is TerminalState.STARTING:
            raise Refusal(CHANNEL_RESUME_EXPIRED, f"the terminal is {state}")

    def _replay(self, terminal: Terminal, session: Any) -> bool:
        """Send the retained tail between the replay frames; ``False`` when the session cannot take it yet."""
        snapshot = terminal.scrollback.snapshot_and_subscribe()
        frames = [struct.pack(">BQ", TAG_REPLAY_BEGIN, snapshot.dropped)]
        frames += [
            bytes([TAG_DATA]) + snapshot.data[start : start + CHUNK]
            for start in range(0, len(snapshot.data), CHUNK)
        ]
        frames.append(bytes([TAG_REPLAY_END]))
        if not all(self._send(session, frame) for frame in frames):
            return False
        terminal.cursor = snapshot.offset
        terminal.exit_delivered = False
        return True

    def detach(self, terminal: Terminal) -> None:
        """The client left: stop delivering and move a Running terminal to Detached."""
        with terminal.lock:
            terminal.session = None
            if terminal.state is TerminalState.RUNNING:
                terminal.apply(TerminalEvent.CLIENT_DETACHED)
                terminal.mark = self._clock()

    # -- input -----------------------------------------------------------------
    def handle_frame(self, terminal: Terminal, payload: bytes) -> None:
        """Take one client frame: input bytes or a resize."""
        if terminal.state is not TerminalState.RUNNING:
            raise Refusal(TERMINAL_STATE_ILLEGAL, f"the terminal is {terminal.state}")
        if not payload:
            raise Refusal(TERMINAL_FRAME_INVALID, "an empty frame")
        tag, body = payload[0], bytes(payload[1:])
        if tag == TAG_DATA:
            self._write(terminal, body)
        elif tag == TAG_RESIZE and len(body) == 4:
            cols, rows = struct.unpack(">HH", body)
            self._resize(terminal, cols, rows)
        else:
            raise Refusal(TERMINAL_FRAME_INVALID, f"frame tag {tag} is not accepted")

    def _resize(self, terminal: Terminal, cols: int, rows: int) -> None:
        process = terminal.process
        assert process is not None and process.master_fd is not None
        set_window(process.master_fd, cols, rows)
        terminal.cols, terminal.rows = cols, rows

    def _write(self, terminal: Terminal, data: bytes) -> None:
        process = terminal.process
        assert process is not None and process.master_fd is not None
        fd = process.master_fd
        deadline = time.monotonic() + _WRITE_WAIT_S
        view = memoryview(data)
        while view:
            try:
                view = view[os.write(fd, view) :]
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise Refusal(
                        TERMINAL_STATE_ILLEGAL, "the shell is not reading input"
                    ) from None
                select.select([], [fd], [], 0.2)

    # -- end -------------------------------------------------------------------
    def kill(self, terminal: Terminal, escalate: bool = True) -> None:
        """Kill a terminal: hang up its process group, then kill it after the grace period."""
        terminal.apply(TerminalEvent.KILL)
        process = terminal.process
        if process is None:
            return
        process.kill(signal.SIGHUP)
        if escalate:
            self._arm(process)

    @staticmethod
    def _arm(process: spawn.SpawnedProcess) -> None:
        """Kill ``process`` after the hang-up grace period when it is still alive."""
        timer = threading.Timer(
            spawn.HANGUP_GRACE_S, TerminalManager._escalate, args=(process,)
        )
        timer.daemon = True
        timer.start()

    @staticmethod
    def _escalate(process: spawn.SpawnedProcess) -> None:
        if process.alive():
            process.kill(signal.SIGKILL)

    def on_workspace_stopped(self, workspace_id: str) -> None:
        """The stop hook: end every terminal of a workspace that stopped."""
        self.kill_all(workspace_id)

    def kill_all(self, workspace_id: str, grace: float = spawn.HANGUP_GRACE_S) -> int:
        """End every terminal of a workspace within ``grace`` plus one second."""
        victims = self.active(workspace_id)
        for terminal in victims:
            try:
                self.kill(terminal, escalate=False)
            except Refusal:
                continue
        processes = [t.process for t in victims if t.process is not None]
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline and any(p.alive() for p in processes):
            time.sleep(0.02)
        for process in processes:
            self._escalate(process)
        end = time.monotonic() + 1.0
        while time.monotonic() < end and any(p.alive() for p in processes):
            time.sleep(0.02)
        return len(victims)

    def tick(self) -> None:
        """Apply time: kill a terminal detached too long and forget those retained long enough."""
        now = self._clock()
        settings = self.services.settings
        with self._lock:
            terminals = list(self._terminals.values())
        for terminal in terminals:
            if (
                terminal.state is TerminalState.DETACHED
                and now - terminal.mark >= settings.terminal_detach_ttl_s
            ):
                self._timeout(terminal)
            elif terminal.state in (TerminalState.EXITED, TerminalState.KILLED) and (
                terminal.mark and now - terminal.mark >= settings.terminal_retain_s
            ):
                with self._lock:
                    self._terminals.pop(terminal.terminal_id, None)

    def _timeout(self, terminal: Terminal) -> None:
        terminal.apply(TerminalEvent.DETACH_TIMEOUT)
        terminal.mark = self._clock()
        if terminal.process is not None:
            terminal.process.kill(signal.SIGHUP)
            self._arm(terminal.process)
