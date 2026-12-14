"""Platform-portable filesystem primitives for descriptor-anchored operations.

POSIX can open a directory as a file descriptor and address its children with
``dir_fd=``.  Windows cannot: ``os.open`` on a directory fails and ``dir_fd``
is unsupported.  This module offers one API for both:

* when the platform supports ``dir_fd`` (:func:`native_dir_fd`) every call
  delegates straight to ``os``;
* otherwise a *directory handle* is a small opaque integer token mapped to its
  verified absolute path.  Each open re-checks with ``lstat`` that the entry is
  a real directory and not a symlink, junction or other reparse point, so link
  components are still refused (the TOCTOU window the descriptors close on
  POSIX is narrower to defend on Windows, where a held directory handle cannot
  be renamed away only if it was opened with delete sharing denied).

It also owns the portable resolution of user state/config/cache directories
(XDG on POSIX, ``LOCALAPPDATA``/``APPDATA`` on Windows) and process-group
termination, so callers never branch on the platform themselves.
"""

from __future__ import annotations

import importlib
import itertools
import os
import shutil
import signal
import stat
import subprocess  # taskkill with a fixed argv
import sys
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_TOKEN_BASE = 1 << 30
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400

_lock = threading.Lock()
_tokens: dict[int, str] = {}
_counter = itertools.count(_TOKEN_BASE)


def native_dir_fd() -> bool:
    """Return whether directory descriptors and ``dir_fd=`` are available."""
    return os.name == "posix" and os.open in os.supports_dir_fd


def is_windows() -> bool:
    return os.name == "nt"


# --------------------------------------------------------------------------
# Handles
# --------------------------------------------------------------------------


def is_token(fd: int) -> bool:
    with _lock:
        return fd in _tokens


def _register(path: str) -> int:
    with _lock:
        token = next(_counter)
        _tokens[token] = path
        return token


def _path_of(fd: int) -> str:
    with _lock:
        return _tokens[fd]


def _child(parent_fd: int | None, name: str) -> str:
    if parent_fd is None:
        return name
    return os.path.join(_path_of(parent_fd), name)


def _is_link(result: os.stat_result) -> bool:
    if stat.S_ISLNK(result.st_mode):
        return True
    attributes = getattr(result, "st_file_attributes", 0)
    return bool(attributes & _FILE_ATTRIBUTE_REPARSE_POINT)


def stat_no_follow(target: str | os.PathLike[str]) -> os.stat_result:
    """Stat one entry without following links, with a comparable identity.

    On Windows ``os.lstat`` and ``os.stat`` report different ``st_dev`` and
    ``st_ino`` for the same directory, so an identity captured by one never
    equals one captured by the other.  Links and reparse points are detected
    with ``lstat`` and returned as is; everything else is re-read with
    ``os.stat`` so all identities come from the same source.
    """
    result = os.lstat(target)
    if not is_windows() or stat.S_ISLNK(result.st_mode):
        return result
    if _is_link(result):
        raise OSError(f"{str(target)!r} is a reparse point")
    return os.stat(target)


def directory_open_flags() -> int:
    """Flags for opening a directory that cannot follow a symlink."""
    return (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )


def file_flags(flags: int) -> int:
    """Add the binary flag Windows needs to avoid newline translation."""
    return flags | getattr(os, "O_BINARY", 0)


def venv_python(venv: Path) -> Path:
    """The interpreter inside a virtual environment (``Scripts`` on Windows)."""
    if is_windows():
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def cache_entry_name(key: str) -> str:
    """Directory name for a cache key such as ``v2:<digest>``.

    NTFS rejects ``:`` in a path component, so Windows stores ``v2-<digest>``;
    POSIX keeps the key unchanged.
    """
    return key.replace(":", "-") if is_windows() else key


def open_directory(name: str, parent_fd: int | None = None) -> int:
    """Open one directory (relative to ``parent_fd``) without following links."""
    if native_dir_fd():
        if parent_fd is None:
            return os.open(name, directory_open_flags())
        return os.open(name, directory_open_flags(), dir_fd=parent_fd)
    target = _child(parent_fd, name)
    result = os.lstat(target)
    if _is_link(result):
        raise OSError(f"{target!r} is a symlink or reparse point")
    if not stat.S_ISDIR(result.st_mode):
        raise NotADirectoryError(target)
    return _register(target)


def open_root(anchor: str | None = None) -> int:
    """Open the filesystem root; on Windows the root of ``anchor``'s drive.

    ``anchor`` is the drive anchor of the path being opened (``C:\\``); it
    defaults to the current drive.  A path on another drive must not be
    resolved against the working directory's drive.
    """
    if native_dir_fd():
        return os.open(os.sep, directory_open_flags())
    return _register(anchor or Path(os.getcwd()).anchor or os.sep)


def open_entry(name: str, flags: int, mode: int = 0o777, *, dir_fd: int | None) -> int:
    """Open a file entry relative to ``dir_fd``; a final link is refused."""
    if native_dir_fd() and dir_fd is not None:
        return os.open(name, flags, mode, dir_fd=dir_fd)
    target = _child(dir_fd, name) if dir_fd is not None else name
    try:
        existing = os.lstat(target)
    except FileNotFoundError:
        existing = None
    if existing is not None and _is_link(existing):
        raise OSError(f"{target!r} is a symlink or reparse point")
    return os.open(target, file_flags(flags), mode)


def stat_entry(name: str, *, dir_fd: int) -> os.stat_result:
    if native_dir_fd():
        return os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    return stat_no_follow(_child(dir_fd, name))


def fstat(fd: int) -> os.stat_result:
    if is_token(fd):
        return os.stat(_path_of(fd))
    return os.fstat(fd)


def close(fd: int) -> None:
    with _lock:
        if _tokens.pop(fd, None) is not None:
            return
    os.close(fd)


def dup(fd: int) -> int:
    if is_token(fd):
        return _register(_path_of(fd))
    return os.dup(fd)


def mkdir(name: str, mode: int = 0o755, *, dir_fd: int) -> None:
    if native_dir_fd():
        os.mkdir(name, mode=mode, dir_fd=dir_fd)
    else:
        os.mkdir(_child(dir_fd, name), mode=mode)


def unlink(name: str, *, dir_fd: int) -> None:
    if native_dir_fd():
        os.unlink(name, dir_fd=dir_fd)
    else:
        os.unlink(_child(dir_fd, name))


def rmdir(name: str, *, dir_fd: int) -> None:
    if native_dir_fd():
        os.rmdir(name, dir_fd=dir_fd)
    else:
        os.rmdir(_child(dir_fd, name))


def replace(src: str, dst: str, *, dir_fd: int) -> None:
    if native_dir_fd():
        os.replace(src, dst, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    else:
        os.replace(_child(dir_fd, src), _child(dir_fd, dst))


def scandir_names(fd: int) -> list[str]:
    if is_token(fd):
        with os.scandir(_path_of(fd)) as iterator:
            return [entry.name for entry in iterator]
    with os.scandir(fd) as iterator:
        return [entry.name for entry in iterator]


def fsync_directory(fd: int) -> None:
    """Flush a directory; Windows has no directory fsync, so it is a no-op."""
    if is_token(fd):
        return
    os.fsync(fd)


def fsync_directory_path(path: str | os.PathLike[str]) -> None:
    """Durably flush the directory at ``path`` (no-op on Windows, which cannot)."""
    if is_windows():
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def fd_path(fd: int) -> str:
    """A path a child process can use to reach the directory behind ``fd``."""
    if is_token(fd):
        return _path_of(fd)
    return f"/proc/self/fd/{fd}"


def child_pass_fds(fds: tuple[int, ...]) -> tuple[int, ...]:
    """Descriptors to inherit into a child (none for emulated handles)."""
    return tuple(fd for fd in fds if not is_token(fd))


def popen_fd_kwargs(fds: tuple[int, ...]) -> dict[str, Any]:
    """``Popen`` kwargs that inherit real descriptors; empty on Windows."""
    real = child_pass_fds(fds)
    if is_windows() or not real:
        return {}
    return {"pass_fds": real}


# --------------------------------------------------------------------------
# Directory links
# --------------------------------------------------------------------------

_ERROR_PRIVILEGE_NOT_HELD = 1314


def is_link(path: str | os.PathLike[str]) -> bool:
    """True for a symlink, or a directory junction on Windows."""
    return os.path.islink(path) or getattr(os.path, "isjunction", lambda _p: False)(
        path
    )


def read_link(path: str | os.PathLike[str]) -> str:
    """``os.readlink`` without the Windows ``\\\\?\\`` extended-length prefix."""
    value = os.readlink(path)
    if (
        is_windows()
        and value.startswith("\\\\?\\")
        and not value.startswith("\\\\?\\UNC")
    ):
        return value[4:]
    return value


def create_dir_link(
    link: str | os.PathLike[str], target: str | os.PathLike[str]
) -> None:
    """Create a directory link, falling back to a junction on Windows.

    Windows symlinks need the symlink privilege (or Developer Mode); a junction
    needs neither and is equivalent for local directory targets.
    """
    try:
        os.symlink(target, link, target_is_directory=True)
    except OSError as exc:
        if (
            not is_windows()
            or getattr(exc, "winerror", None) != _ERROR_PRIVILEGE_NOT_HELD
        ):
            raise
        winapi: Any = importlib.import_module("_winapi")  # Windows-only stdlib module

        winapi.CreateJunction(os.fspath(target), os.fspath(link))


def replace_link(staged: str | os.PathLike[str], link: str | os.PathLike[str]) -> None:
    """Move ``staged`` onto ``link``; atomic on POSIX, remove-then-move on Windows.

    ``os.replace`` cannot overwrite an existing directory link on Windows.
    """
    if is_windows() and is_link(link):
        os.rmdir(link)  # removes a directory symlink or junction, not its target
    os.replace(staged, link)


# --------------------------------------------------------------------------
# User directories
# --------------------------------------------------------------------------


def _env_dir(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else None


def home_dir() -> Path:
    """User home: ``HOME`` first, then ``USERPROFILE`` (Windows), then pathlib."""
    return _env_dir("HOME") or _env_dir("USERPROFILE") or Path.home()


def state_home() -> Path:
    """``XDG_STATE_HOME`` or the platform equivalent."""
    explicit = _env_dir("XDG_STATE_HOME")
    if explicit:
        return explicit
    if is_windows():
        return _env_dir("LOCALAPPDATA") or home_dir() / "AppData" / "Local"
    return home_dir() / ".local" / "state"


def config_home() -> Path:
    """``XDG_CONFIG_HOME`` or the platform equivalent."""
    explicit = _env_dir("XDG_CONFIG_HOME")
    if explicit:
        return explicit
    if is_windows():
        return _env_dir("APPDATA") or home_dir() / "AppData" / "Roaming"
    return home_dir() / ".config"


def cache_home() -> Path:
    explicit = _env_dir("XDG_CACHE_HOME")
    if explicit:
        return explicit
    if is_windows():
        return _env_dir("LOCALAPPDATA") or home_dir() / "AppData" / "Local"
    return home_dir() / ".cache"


# --------------------------------------------------------------------------
# Processes
# --------------------------------------------------------------------------


#: ``Popen`` kwargs that put a child in its own group/session.
def new_group_kwargs() -> dict[str, Any]:
    if is_windows():
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    return {"start_new_session": True}


def force_signal() -> int:
    """SIGKILL where it exists; Windows has none, so use its SIGBREAK."""
    return getattr(signal, "SIGKILL", getattr(signal, "SIGBREAK", signal.SIGABRT))


def terminate_process_group(process: subprocess.Popen, *, force: bool = False) -> None:
    """Terminate ``process``' group (POSIX) or whole tree (Windows).

    ``force`` selects SIGKILL / ``taskkill /F`` instead of SIGTERM.  Windows has
    no process groups in the POSIX sense, so the tree is killed with the stock
    ``taskkill`` tool; a graceful request maps to ``Popen.terminate``.
    """
    if is_windows() or not hasattr(os, "killpg"):
        if process.poll() is not None:
            return
        if not force:
            process.terminate()
            return
        result = subprocess.run(  # fixed argv, no shell
            [
                shutil.which("taskkill") or "taskkill",
                "/T",
                "/F",
                "/PID",
                str(process.pid),
            ],
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            process.kill()
        return
    sig = signal.SIGKILL if force else signal.SIGTERM
    os.killpg(os.getpgid(process.pid), sig)


def cpu_count() -> int:
    """CPUs usable by this process (affinity-aware where supported)."""
    getter = getattr(os, "sched_getaffinity", None)
    if getter is not None:
        return len(getter(0))
    return os.cpu_count() or 1


def hostname() -> str:
    uname = getattr(os, "uname", None)
    if uname is not None:
        return uname().nodename
    import platform

    return platform.node()


def temp_root() -> Path:
    """Platform temporary directory (never a hard-coded ``/tmp``)."""
    import tempfile

    return Path(tempfile.gettempdir())


# --------------------------------------------------------------------------
# Script launching
# --------------------------------------------------------------------------


def _windows_posix_shell() -> str | None:
    """The POSIX ``sh`` shipped with Git for Windows, or a ``sh`` on PATH."""
    found = shutil.which("sh")
    if found:
        return found
    git = shutil.which("git")
    if git:
        root = Path(git).resolve().parent.parent
        for candidate in (root / "usr" / "bin" / "sh.exe", root / "bin" / "sh.exe"):
            if candidate.exists():
                return str(candidate)
    return None


def _shebang_interpreter(script: Path) -> str | None:
    try:
        with script.open("rb") as handle:
            first = handle.readline(512)
    except OSError:
        return None
    if not first.startswith(b"#!"):
        return None
    words = first[2:].decode("utf-8", "replace").split()
    if not words:
        return None
    if Path(words[0]).name == "env" and len(words) > 1:
        return Path(words[1]).name
    return Path(words[0]).name


def launchable_argv(argv: Sequence[str], cwd: str | os.PathLike[str]) -> list[str]:
    """Make a declared command line launchable on this platform.

    POSIX returns *argv* unchanged.  Windows cannot execute a ``#!`` script or
    a ``.venv/bin/python`` path directly, so the venv interpreter maps to
    ``Scripts/python.exe`` and a shebang script runs under its interpreter
    (``sh`` from Git for Windows, or the running Python).  An interpreter that
    is not available raises ``OSError`` naming the script and interpreter.
    """
    command = list(argv)
    if not is_windows() or not command:
        return command
    head = command[0].replace("\\", "/")
    parts = head.split("/")
    if len(parts) >= 2 and parts[-2] == "bin" and parts[-1].startswith("python"):
        declared = Path(cwd) / command[0]
        parts[-2:] = ["Scripts", "python.exe"]
        if (Path(cwd) / "/".join(parts)).exists() or not declared.is_file():
            command[0] = "/".join(parts)
            return command
        # No Windows interpreter exists, but the declared ``bin/python`` is a
        # real file (a launcher script): run that file under its interpreter.
    script = Path(cwd) / command[0]
    if not script.is_file():
        return command
    interpreter = _shebang_interpreter(script)
    if interpreter is None:
        return command
    if interpreter.startswith("python"):
        resolved: str | None = sys.executable
    elif interpreter in {"sh", "bash"}:
        resolved = _windows_posix_shell()
    else:
        resolved = shutil.which(interpreter)
    if resolved is None:
        raise OSError(
            f"cannot run {command[0]}: its shebang interpreter {interpreter!r} "
            "is not available on Windows"
        )
    return [resolved, *command]


def pre_commit_launcher(env: Mapping[str, str] | None = None) -> list[str]:
    """The argv prefix that starts pre-commit on this host.

    A ``pre-commit`` console script reachable on ``PATH`` wins.  When it is not
    (a venv ``Scripts`` directory that is not on ``PATH``, common on Windows),
    the running interpreter launches the same package with ``-m pre_commit``.
    """
    path = (env if env is not None else os.environ).get("PATH")
    found = shutil.which("pre-commit", path=path)
    if found:
        return [found]
    return [sys.executable, "-m", "pre_commit"]
