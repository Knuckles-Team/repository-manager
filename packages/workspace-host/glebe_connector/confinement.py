"""Root confinement: every path is resolved to a descriptor inside the workspace root.

``confine`` opens the root once and walks each segment with ``dir_fd`` and
``O_NOFOLLOW``, so a directory swapped for a symlink during the walk cannot leave
the root. A symlink that points inside the root is followed by reading its target
and walking it from the same descriptors; a symlink that points outside is never
followed (``PATH_ESCAPE``).
"""

from __future__ import annotations

import errno
import os
import stat
from dataclasses import dataclass, field

from glebe_connector.errors import FILE_NOT_FOUND, PATH_ESCAPE, Refusal

_MAX_LINKS = 40
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _escape(detail: str = "path leaves the workspace root") -> Refusal:
    return Refusal(PATH_ESCAPE, detail)


def split_relative(path: str) -> list[str]:
    """The segments of a caller path; absolute, ``..`` and NUL refuse."""
    if "\x00" in path:
        raise _escape("path holds a NUL byte")
    if path.startswith("/"):
        raise _escape("path is absolute")
    segments = [s for s in path.split("/") if s not in ("", ".")]
    if ".." in segments:
        raise _escape("path holds a parent segment")
    return segments


@dataclass
class Resolved:
    """A confined path: the descriptor of its parent directory and its final name.

    ``name`` is ``"."`` for the root itself. ``exists`` is false when the final
    name is not there yet (a create or a first write).
    """

    dir_fd: int
    name: str
    rel: str
    exists: bool
    _closed: bool = field(default=False, repr=False)

    def close(self) -> None:
        """Release the parent descriptor."""
        if not self._closed:
            self._closed = True
            os.close(self.dir_fd)

    def __enter__(self) -> Resolved:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def lstat(self) -> os.stat_result:
        """Status of the final name without following a symlink."""
        return os.stat(self.name, dir_fd=self.dir_fd, follow_symlinks=False)

    def open(self, flags: int, mode: int = 0o666) -> int:
        """Open the final name through the parent descriptor, never through a symlink."""
        try:
            return os.open(
                self.name,
                flags | os.O_NOFOLLOW | os.O_CLOEXEC,
                mode,
                dir_fd=self.dir_fd,
            )
        except OSError as error:
            if error.errno == errno.ELOOP:
                raise _escape() from None
            if error.errno == errno.ENOENT:
                raise Refusal(FILE_NOT_FOUND, self.rel) from None
            raise


def _inside(target: str, real_root: str) -> list[str] | None:
    """Root-relative segments of an absolute target, or ``None`` outside the root."""
    normal = os.path.normpath(target)
    if normal == real_root:
        return []
    prefix = real_root.rstrip("/") + "/"
    if normal.startswith(prefix):
        return [s for s in normal[len(prefix) :].split("/") if s]
    return None


class _Walk:
    """The state of one walk: the open directory descriptors and the segments left."""

    def __init__(self, root: str, pending: list[str], follow_last: bool) -> None:
        self.real_root = os.path.realpath(root)
        self.pending = pending
        self.follow_last = follow_last
        self.stack: list[int] = []
        self.names: list[str] = []
        self.links = 0

    def open_root(self) -> None:
        try:
            self.stack.append(os.open(self.real_root, _DIR_FLAGS))
        except OSError:
            raise Refusal(
                FILE_NOT_FOUND, "the workspace root is not available"
            ) from None

    def close(self) -> None:
        for fd in self.stack:
            os.close(fd)
        self.stack.clear()

    def run(self) -> Resolved:
        """Walk to the final name; every descriptor but the parent's is closed."""
        while self.pending:
            found = self._step(self.pending.pop(0), last=not self.pending)
            if found is not None:
                return found
        return self._finish(".", exists=True)

    def _step(self, segment: str, *, last: bool) -> Resolved | None:
        if segment in ("", "."):
            return None
        if segment == "..":
            self._up()
            return None
        try:
            info = os.stat(segment, dir_fd=self.stack[-1], follow_symlinks=False)
        except FileNotFoundError:
            if last:
                return self._finish(segment, exists=False)
            raise Refusal(FILE_NOT_FOUND, "/".join([*self.names, segment])) from None
        if stat.S_ISLNK(info.st_mode) and (self.follow_last or not last):
            self._follow(segment)
            return None
        if last:
            return self._finish(segment, exists=True)
        self._descend(segment)
        return None

    def _up(self) -> None:
        if len(self.stack) == 1:
            raise _escape()
        os.close(self.stack.pop())
        self.names.pop()

    def _descend(self, segment: str) -> None:
        try:
            self.stack.append(os.open(segment, _DIR_FLAGS, dir_fd=self.stack[-1]))
        except OSError as error:
            if error.errno in (errno.ELOOP, errno.ENOTDIR):
                raise _escape() from None
            raise
        self.names.append(segment)

    def _follow(self, segment: str) -> None:
        """Replace a symlink segment by its target; a target outside the root escapes."""
        self.links += 1
        if self.links > _MAX_LINKS:
            raise _escape("too many symbolic links")
        target = os.readlink(segment, dir_fd=self.stack[-1])
        if not target.startswith("/"):
            self.pending = [*target.split("/"), *self.pending]
            return
        relative = _inside(target, self.real_root)
        if relative is None:
            raise _escape("symbolic link points outside the root")
        for fd in self.stack[1:]:
            os.close(fd)
        del self.stack[1:]
        self.names.clear()
        self.pending = [*relative, *self.pending]

    def _finish(self, name: str, *, exists: bool) -> Resolved:
        keep = self.stack.pop()
        self.close()
        rel = "/".join(self.names) if name == "." else "/".join([*self.names, name])
        return Resolved(dir_fd=keep, name=name, rel=rel, exists=exists)


def confine(root: str, path: str, *, follow_last: bool = True) -> Resolved:
    """Resolve ``path`` under ``root`` to a :class:`Resolved`.

    ``follow_last`` follows a final symlink that points inside the root (read and
    write); delete and rename pass false and act on the link itself.

    Raises:
        Refusal: ``PATH_ESCAPE`` for an absolute path, a parent segment, a NUL
            byte or a path that resolves outside the root; ``FILE_NOT_FOUND`` for
            a missing intermediate directory.
    """
    walk = _Walk(root, split_relative(path), follow_last)
    walk.open_root()
    try:
        return walk.run()
    except BaseException:
        walk.close()
        raise
