"""File operations confined to the workspace root.

Every path passes ``confine``; every operation then works through the returned
descriptor. ``rev`` of a file is the SHA-256 hex of its content, cached by
device, inode, size and modification time so a listing does not rehash.
"""

from __future__ import annotations

import base64
import binascii
import errno
import fcntl
import hashlib
import os
import secrets
import stat
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from glebe_connector.confinement import Resolved, confine
from glebe_connector.errors import (
    FILE_CONFLICT,
    FILE_NOT_FOUND,
    PATH_ESCAPE,
    FileConflict,
    Refusal,
)
from glebe_connector.limits import check_size, looks_binary
from glebe_connector.models import (
    Encoding,
    FileEntry,
    FileKind,
    FilePage,
    FileRead,
    FileWriteResult,
    RemovedPaths,
)
from glebe_connector.secret_paths import is_secret_path
from glebe_connector.settings import Settings

PAGE = 1000
MAX_REMOVED = 100000
_HASH_BLOCK = 1024 * 1024
_CACHE_MAX = 50000


class _RevCache:
    """Content revisions keyed by file identity; a changed size or mtime misses."""

    def __init__(self) -> None:
        self._items: dict[tuple[int, int, int, int], str] = {}
        self._lock = threading.Lock()

    @staticmethod
    def key(info: os.stat_result) -> tuple[int, int, int, int]:
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)

    def get(self, info: os.stat_result) -> str | None:
        with self._lock:
            return self._items.get(self.key(info))

    def put(self, info: os.stat_result, rev: str) -> None:
        with self._lock:
            if len(self._items) >= _CACHE_MAX:
                self._items.clear()
            self._items[self.key(info)] = rev


_revs = _RevCache()


def _hash_fd(fd: int) -> str:
    digest = hashlib.sha256()
    offset = 0
    while block := os.pread(fd, _HASH_BLOCK, offset):
        digest.update(block)
        offset += len(block)
    return digest.hexdigest()


def rev_of_fd(fd: int) -> str:
    """The content revision of an open regular file."""
    info = os.fstat(fd)
    cached = _revs.get(info)
    if cached is not None:
        return cached
    rev = _hash_fd(fd)
    _revs.put(os.fstat(fd), rev)
    return rev


def _rev_of(res: Resolved, settings: Settings | None) -> str:
    """Revision of the file at ``res``; empty above the hard limit (never hashed)."""
    info = res.lstat()
    if settings is not None and info.st_size > settings.hard_max:
        return ""
    cached = _revs.get(info)
    if cached is not None:
        return cached
    fd = res.open(os.O_RDONLY)
    try:
        return rev_of_fd(fd)
    finally:
        os.close(fd)


def _kind(mode: int) -> FileKind:
    if stat.S_ISREG(mode):
        return "file"
    if stat.S_ISDIR(mode):
        return "dir"
    if stat.S_ISLNK(mode):
        return "symlink"
    return "unknown"


def _join(directory: str, name: str) -> str:
    return f"{directory}/{name}" if directory else name


def _entry(
    root: str, directory: str, dir_fd: int, name: str, settings: Settings | None
) -> FileEntry:
    """One entry; an inward symlink shows its target's kind, any other symlink its text."""
    info = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    hint = is_secret_path(name)
    if stat.S_ISLNK(info.st_mode):
        try:
            with confine(root, _join(directory, name)) as target:
                if target.exists and target.name != ".":
                    entry = _entry(root, "", target.dir_fd, target.name, settings)
                    return entry.model_copy(update={"name": name, "secret_hint": hint})
        except Refusal:
            pass
        text = os.readlink(name, dir_fd=dir_fd)
        return FileEntry(
            name=name,
            kind="symlink",
            size=info.st_size,
            mtime_ns=info.st_mtime_ns,
            secret_hint=hint,
            link_target=text,
        )
    rev = ""
    if stat.S_ISREG(info.st_mode):
        rev = _entry_rev(dir_fd, name, info, settings)
    return FileEntry(
        name=name,
        kind=_kind(info.st_mode),
        size=info.st_size,
        mtime_ns=info.st_mtime_ns,
        rev=rev,
        secret_hint=hint,
    )


def _entry_rev(
    dir_fd: int, name: str, info: os.stat_result, settings: Settings | None
) -> str:
    if settings is not None and info.st_size > settings.hard_max:
        return ""
    cached = _revs.get(info)
    if cached is not None:
        return cached
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
    except OSError:
        return ""
    try:
        return rev_of_fd(fd)
    finally:
        os.close(fd)


def _decode_cursor(cursor: str | None) -> str | None:
    if not cursor:
        return None
    try:
        return base64.urlsafe_b64decode(cursor.encode()).decode()
    except (binascii.Error, UnicodeDecodeError):
        raise ValueError("cursor is not a listing cursor") from None


def _encode_cursor(name: str) -> str:
    return base64.urlsafe_b64encode(name.encode()).decode()


def _open_dir(res: Resolved) -> int:
    if not res.exists:
        raise Refusal(FILE_NOT_FOUND, res.rel)
    try:
        return res.open(os.O_RDONLY | os.O_DIRECTORY)
    except OSError as error:
        if error.errno == errno.ENOTDIR:
            raise Refusal(FILE_NOT_FOUND, f"{res.rel} is not a directory") from None
        raise


def list_page(
    root: str,
    path: str,
    cursor: str | None = None,
    settings: Settings | None = None,
    page: int = PAGE,
) -> FilePage:
    """One page of at most 1000 entries in name order after ``cursor``."""
    after = _decode_cursor(cursor)
    page = min(page, PAGE)
    with confine(root, path) as res:
        fd = _open_dir(res)
        try:
            with os.scandir(fd) as scan:
                names = sorted(e.name for e in scan)
            start = 0
            if after is not None:
                import bisect

                start = bisect.bisect_right(names, after)
            chosen = names[start : start + page]
            directory = res.rel if res.name == "." else res.rel
            entries = []
            for name in chosen:
                try:
                    entries.append(_entry(root, directory, fd, name, settings))
                except FileNotFoundError:
                    continue
            more = start + page < len(names)
            return FilePage(
                entries=entries,
                next_cursor=_encode_cursor(chosen[-1]) if more and chosen else None,
            )
        finally:
            os.close(fd)


def stat_path(root: str, path: str, settings: Settings | None = None) -> FileEntry:
    """The entry of one path; a symlink is reported as a link, not followed."""
    with confine(root, path, follow_last=False) as res:
        if not res.exists:
            raise Refusal(FILE_NOT_FOUND, res.rel)
        if res.name == ".":
            info = os.fstat(res.dir_fd)
            return FileEntry(
                name="", kind="dir", size=info.st_size, mtime_ns=info.st_mtime_ns
            )
        directory = res.rel.rsplit("/", 1)[0] if "/" in res.rel else ""
        return _entry(root, directory, res.dir_fd, res.name, settings)


def _utf8_prefix(data: bytes, complete: bool) -> tuple[str, int] | None:
    """Decode ``data``; a range that cuts a character keeps the whole ones.

    Returns ``None`` when the bytes are not UTF-8 text.
    """
    try:
        return data.decode("utf-8"), len(data)
    except UnicodeDecodeError as error:
        if not complete and error.reason == "unexpected end of data":
            return data[: error.start].decode("utf-8"), error.start
        return None


def read_range(
    root: str,
    settings: Settings,
    path: str,
    offset: int = 0,
    length: int | None = None,
) -> FileRead:
    """Read at most one chunk from ``offset``; binary content returns as base64."""
    if offset < 0:
        raise ValueError("offset must not be negative")
    want = min(length or settings.chunk, settings.chunk)
    with confine(root, path) as res:
        if not res.exists or res.name == ".":
            raise Refusal(FILE_NOT_FOUND, res.rel)
        info = res.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise Refusal(FILE_NOT_FOUND, f"{res.rel} is not a file")
        check_size(settings, "read", info.st_size)
        fd = res.open(os.O_RDONLY)
        try:
            head = os.pread(fd, settings.sniff, 0)
            data = os.pread(fd, want, offset)
            rev = rev_of_fd(fd)
            size = os.fstat(fd).st_size
        finally:
            os.close(fd)
    binary = looks_binary(head)
    encoding: Encoding
    decoded = None if binary else _utf8_prefix(data, offset + len(data) >= size)
    if decoded is None:
        content, used, encoding = base64.b64encode(data).decode(), len(data), "base64"
        binary = True
    else:
        content, used, encoding = decoded[0], decoded[1], "utf-8"
    end = offset + used
    return FileRead(
        path=res.rel,
        offset=offset,
        length=used,
        content=content,
        encoding=encoding,
        binary=binary,
        rev=rev,
        next_offset=end if end < size else None,
    )


@contextmanager
def _file_lock(locks_dir: Path, rel: str) -> Iterator[None]:
    """A per-file exclusive lock on a sidecar file; 256 buckets keep the directory small."""
    locks_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    bucket = hashlib.sha256(rel.encode()).hexdigest()[:2]
    fd = os.open(locks_dir / f"{bucket}.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _current_rev(res: Resolved, settings: Settings) -> str | None:
    if not res.exists:
        return None
    info = res.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise FileConflict(f"{res.rel} is not a regular file", None)
    return _rev_of(res, settings)


def _check_precondition(if_match: str, current: str | None, rel: str) -> None:
    if if_match == "none":
        if current is not None:
            raise FileConflict(f"{rel} already exists", current)
        return
    if len(if_match) != 64 or any(c not in "0123456789abcdef" for c in if_match):
        raise ValueError("if_match must be none or a content revision")
    if current is None:
        raise Refusal(FILE_NOT_FOUND, rel)
    if current != if_match:
        raise FileConflict(f"{rel} changed since it was read", current)


def write_atomic(
    root: str,
    settings: Settings,
    locks_dir: Path,
    path: str,
    data: bytes,
    if_match: str,
) -> FileWriteResult:
    """Replace the file through a temporary file in its directory and a rename.

    ``if_match`` is the revision the caller read, or ``none`` for a new file. The
    per-file lock makes two writers with one base produce one winner and one
    ``FILE_CONFLICT`` that carries the current revision.
    """
    check_size(settings, "write", len(data))
    with confine(root, path) as res:
        if res.name == ".":
            raise FileConflict("the workspace root is a directory", None)
        with _file_lock(locks_dir, res.rel):
            current = _current_rev(res, settings)
            _check_precondition(if_match, current, res.rel)
            mode = stat.S_IMODE(res.lstat().st_mode) if res.exists else 0o666
            temp = f".{res.name}.{secrets.token_hex(6)}.tmp"
            fd = os.open(
                temp,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                mode,
                dir_fd=res.dir_fd,
            )
            try:
                _write_all(fd, data)
                os.fsync(fd)
                os.close(fd)
                fd = -1
                os.rename(temp, res.name, src_dir_fd=res.dir_fd, dst_dir_fd=res.dir_fd)
                os.fsync(res.dir_fd)
            except BaseException:
                if fd >= 0:
                    os.close(fd)
                with suppress(FileNotFoundError):
                    os.unlink(temp, dir_fd=res.dir_fd)
                raise
            rev = hashlib.sha256(data).hexdigest()
            _revs.put(res.lstat(), rev)
            return FileWriteResult(path=res.rel, rev=rev, size=len(data))


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


def create(
    root: str, settings: Settings, path: str, kind: str, data: bytes = b""
) -> FileEntry:
    """Create a file or a directory with exclusive create."""
    if kind not in ("file", "dir"):
        raise ValueError("kind must be file or dir")
    check_size(settings, "write", len(data))
    with confine(root, path, follow_last=False) as res:
        if res.exists:
            raise FileConflict(f"{res.rel or '.'} already exists", None)
        if kind == "dir":
            os.mkdir(res.name, 0o777, dir_fd=res.dir_fd)
        else:
            fd = os.open(
                res.name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                0o666,
                dir_fd=res.dir_fd,
            )
            try:
                _write_all(fd, data)
            finally:
                os.close(fd)
        return _entry(root, "", res.dir_fd, res.name, settings).model_copy(
            update={"name": res.name}
        )


def _remove_tree(parent_fd: int, name: str, rel: str, removed: list[str]) -> None:
    """Remove a directory tree through descriptors; symlinks are unlinked, never followed."""
    fd = os.open(
        name,
        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
        dir_fd=parent_fd,
    )
    try:
        with os.scandir(fd) as scan:
            children = [(e.name, e.is_dir(follow_symlinks=False)) for e in scan]
        for child, is_dir in children:
            child_rel = _join(rel, child)
            if is_dir:
                _remove_tree(fd, child, child_rel, removed)
            else:
                os.unlink(child, dir_fd=fd)
                _note(removed, child_rel)
    finally:
        os.close(fd)
    os.rmdir(name, dir_fd=parent_fd)
    _note(removed, rel)


def _note(removed: list[str], rel: str) -> None:
    if len(removed) <= MAX_REMOVED:
        removed.append(rel)


def delete(root: str, path: str, recursive: bool = False) -> RemovedPaths:
    """Delete a file, an empty directory, or a directory tree when ``recursive``."""
    with confine(root, path, follow_last=False) as res:
        if res.name == ".":
            raise Refusal(PATH_ESCAPE, "the workspace root cannot be deleted")
        if not res.exists:
            raise Refusal(FILE_NOT_FOUND, res.rel)
        removed: list[str] = []
        if not stat.S_ISDIR(res.lstat().st_mode):
            os.unlink(res.name, dir_fd=res.dir_fd)
            return RemovedPaths(removed=[res.rel])
        try:
            os.rmdir(res.name, dir_fd=res.dir_fd)
            return RemovedPaths(removed=[res.rel])
        except OSError as error:
            if error.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                raise
        if not recursive:
            raise Refusal(
                FILE_CONFLICT, f"{res.rel} is not empty; set recursive to delete it"
            )
        _remove_tree(res.dir_fd, res.name, res.rel, removed)
        return RemovedPaths(
            removed=removed[:MAX_REMOVED], truncated=len(removed) > MAX_REMOVED
        )


def rename(root: str, settings: Settings, path: str, new_path: str) -> FileEntry:
    """Rename or move a path inside the root; an existing target refuses."""
    with (
        confine(root, path, follow_last=False) as src,
        confine(root, new_path, follow_last=False) as dst,
    ):
        if src.name == "." or dst.name == ".":
            raise Refusal(PATH_ESCAPE, "the workspace root cannot be renamed")
        if not src.exists:
            raise Refusal(FILE_NOT_FOUND, src.rel)
        if dst.exists:
            raise FileConflict(f"{dst.rel} already exists", None)
        try:
            os.rename(src.name, dst.name, src_dir_fd=src.dir_fd, dst_dir_fd=dst.dir_fd)
        except OSError as error:
            if error.errno == errno.EINVAL:
                raise FileConflict(f"{src.rel} cannot move into itself", None) from None
            raise
        return _entry(root, "", dst.dir_fd, dst.name, settings)
