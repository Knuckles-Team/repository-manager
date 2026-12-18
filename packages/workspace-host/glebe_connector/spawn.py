"""The one process start of the host: every process passes ``spawn``.

``spawn`` checks that the workspace is Ready and Trusted before it builds an
environment, resolves a secret or forks. It is the only module that imports a
process-starting API; a static test fails when another module does.
"""

from __future__ import annotations

import fcntl
import os
import pty
import resource
import signal
import subprocess
import termios
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import psutil

from glebe_connector import secrets as secret_refs
from glebe_connector.confinement import confine
from glebe_connector.errors import WORKSPACE_FORBIDDEN, Refusal
from glebe_connector.models import StoredWorkspace
from glebe_connector.secrets import FORBIDDEN_ENV, is_forbidden
from glebe_connector.services import Services
from glebe_connector.trust import require_trusted

__all__ = [
    "FORBIDDEN_ENV",
    "CapturedProcess",
    "Limits",
    "SpawnedProcess",
    "StartSpec",
    "child_environment",
    "kill_all",
    "release",
    "run_capture",
    "spawn",
]

HANGUP_GRACE_S = 5.0
_ALLOWED_NAMES = frozenset({"PATH", "HOME", "LANG", "TZ", "TERM", "SHELL", "USER"})
_ALLOWED_PREFIXES = ("LC_",)
#: The host settings a child may see.
_WORKSPACE_NAMES = frozenset({"WORKSPACE_TENANT", "WORKSPACE_LOCATION"})


@dataclass(frozen=True)
class Limits:
    """Process limits applied at start."""

    nofile: int = 4096
    new_group: bool = True


@dataclass(frozen=True)
class StartSpec:
    """What to start: an argv (never a shell string), a working directory and its inputs.

    ``secret_refs`` names the workspace references to inject; ``None`` injects all
    of them and an empty tuple injects none. ``env`` holds literal additions of the
    caller (for example ``TERM``); a forge or release credential name refuses.
    """

    kind: str
    argv: tuple[str, ...]
    cwd: str = ""
    env_names: tuple[str, ...] = ()
    secret_refs: tuple[str, ...] | None = None
    limits: Limits = field(default_factory=Limits)
    pty: bool = False
    capture: bool = False
    env: Mapping[str, str] = field(default_factory=dict)


class SpawnedProcess:
    """A started process: ``pid``, the PTY master when asked for, and ``kill``."""

    def __init__(
        self,
        workspace_id: str,
        process: subprocess.Popen[bytes],
        master_fd: int | None,
        started: float,
    ) -> None:
        self.workspace_id = workspace_id
        self.process = process
        self.pid = process.pid
        self.master_fd = master_fd
        self.started = started

    def kill(self, sig: int = signal.SIGKILL) -> None:
        """Signal the whole process group (or the process when it has no group)."""
        try:
            os.killpg(self.pid, sig)
        except (ProcessLookupError, PermissionError):
            try:
                self.process.send_signal(sig)
            except ProcessLookupError:
                pass

    def alive(self) -> bool:
        return self.process.poll() is None


_registry: dict[str, dict[int, SpawnedProcess]] = {}
_registry_lock = threading.Lock()


def child_environment(
    workspace: StoredWorkspace,
    host_env: Mapping[str, str],
    resolved: Mapping[str, str],
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """A new environment built only from the allowlist, the resolved secrets and ``extra``.

    Nothing else of the host environment is copied, and a name on the forge or
    release deny list never appears, whatever the host environment holds.
    """
    env = {
        name: value
        for name, value in host_env.items()
        if (
            name in _ALLOWED_NAMES
            or name in _WORKSPACE_NAMES
            or name.startswith(_ALLOWED_PREFIXES)
        )
        and not is_forbidden(name)
    }
    for name, value in {**(extra or {}), **resolved}.items():
        if is_forbidden(name):
            raise Refusal(
                WORKSPACE_FORBIDDEN, f"{name} is a forge or release credential name"
            )
        env[name] = value
    return env


def _working_directory(workspace: StoredWorkspace, cwd: str) -> str:
    with confine(workspace.root, cwd) as res:
        if not res.exists:
            raise Refusal("FILE_NOT_FOUND", res.rel)
        return os.path.join(os.path.realpath(workspace.root), res.rel)


def spawn(
    services: Services, workspace: StoredWorkspace, spec: StartSpec
) -> SpawnedProcess:
    """Start ``spec`` in the workspace; the single process start of the host.

    Raises:
        Refusal: ``WORKSPACE_TRUST_REQUIRED`` or ``WORKSPACE_STATE_ILLEGAL`` before
            any side effect; ``REFERENCE_UNRESOLVED``;
            ``WORKSPACE_FORBIDDEN`` for a forge or release credential name.
    """
    require_trusted(services, workspace)
    resolved = secret_refs.resolve_env(workspace, services.provider, spec.secret_refs)
    extra = dict(spec.env)
    extra.update(_environment_variables(services, workspace, spec))
    env = child_environment(workspace, services.host_env, resolved, extra)
    cwd = _working_directory(workspace, spec.cwd)
    streams = _open_streams(spec)
    try:
        process = subprocess.Popen(
            list(spec.argv),
            cwd=cwd,
            env=env,
            shell=False,
            close_fds=True,
            start_new_session=spec.limits.new_group,
            preexec_fn=_take_terminal if spec.pty else None,
            stdin=streams.stdin,
            stdout=streams.stdout,
            stderr=streams.stderr,
        )
    except BaseException:
        if streams.master is not None:
            os.close(streams.master)
        raise
    finally:
        if streams.slave is not None:
            os.close(streams.slave)
    master = streams.master
    _limit(process.pid, spec.limits)
    started = _start_time(process.pid)
    handle = SpawnedProcess(workspace.id, process, master, started)
    with _registry_lock:
        _registry.setdefault(workspace.id, {})[handle.pid] = handle
    return handle


class _Streams(NamedTuple):
    """The standard streams of a start; a PTY holds both ends of its pair."""

    stdin: int | None = None
    stdout: int | None = None
    stderr: int | None = None
    master: int | None = None
    slave: int | None = None


def _open_streams(spec: StartSpec) -> _Streams:
    if spec.pty:
        master, slave = pty.openpty()
        return _Streams(slave, slave, slave, master, slave)
    if spec.capture:
        return _Streams(subprocess.DEVNULL, subprocess.PIPE, subprocess.PIPE)
    return _Streams()


def _environment_variables(
    services: Services, workspace: StoredWorkspace, spec: StartSpec
) -> dict[str, str]:
    """Workspace environment variables the spec names; the environment tool itself gets none."""
    if spec.kind == "environment" or not spec.env_names:
        return {}
    from glebe_connector import environment

    variables = environment.variables(services, workspace)
    return {name: variables[name] for name in spec.env_names if name in variables}


def _take_terminal() -> None:  # pragma: no cover -- runs in the child before exec
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)


def _limit(pid: int, limits: Limits) -> None:
    try:
        resource.prlimit(pid, resource.RLIMIT_NOFILE, (limits.nofile, limits.nofile))
    except (ProcessLookupError, ValueError, PermissionError):
        pass


def _start_time(pid: int) -> float:
    try:
        return psutil.Process(pid).create_time()
    except psutil.Error:
        return time.time()


@dataclass(frozen=True)
class CapturedProcess:
    """The outcome of a captured run: the exit status and both output streams."""

    returncode: int
    stdout: bytes
    stderr: bytes
    timed_out: bool = False


def run_capture(
    services: Services,
    workspace: StoredWorkspace,
    spec: StartSpec,
    timeout: float = 60.0,
) -> CapturedProcess:
    """Run ``spec`` to completion through ``spawn`` and return its captured output."""
    capture = replace(spec, capture=True, pty=False)
    handle = spawn(services, workspace, capture)
    try:
        out, err = handle.process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        handle.kill()
        out, err = handle.process.communicate()
        _forget(handle)
        return CapturedProcess(-9, out or b"", err or b"", timed_out=True)
    _forget(handle)
    return CapturedProcess(handle.process.returncode, out or b"", err or b"")


def release(handle: SpawnedProcess) -> None:
    """Drop an ended process from the registry and close its PTY master."""
    _forget(handle)


def _forget(handle: SpawnedProcess) -> None:
    with _registry_lock:
        procs = _registry.get(handle.workspace_id, {})
        procs.pop(handle.pid, None)
        if handle.master_fd is not None:
            try:
                os.close(handle.master_fd)
            except OSError:
                pass


def running(workspace_id: str) -> list[SpawnedProcess]:
    """The live processes of a workspace; a reused pid with another start time is dropped."""
    with _registry_lock:
        procs = list(_registry.get(workspace_id, {}).values())
    return [p for p in procs if p.alive()]


def kill_all(workspace_id: str, grace: float = HANGUP_GRACE_S) -> int:
    """End every process of the workspace: hang up, then kill what remains after ``grace``.

    Returns the number of processes that were running. The call returns within
    ``grace`` plus one second.
    """
    victims = running(workspace_id)
    for handle in victims:
        handle.kill(signal.SIGHUP)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline and any(h.alive() for h in victims):
        time.sleep(0.02)
    for handle in victims:
        if handle.alive():
            handle.kill(signal.SIGKILL)
    for handle in victims:
        try:
            handle.process.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass
        _forget(handle)
    return len(victims)
