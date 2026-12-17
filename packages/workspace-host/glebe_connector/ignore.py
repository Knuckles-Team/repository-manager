"""One ignore-file matcher, shared by the watch channel and the search tool."""

from __future__ import annotations

from pathlib import Path

import pathspec

IGNORE_FILES = (".gitignore", ".ignore")


class IgnoreMatcher:
    """Matches a root-relative path against the root ``.gitignore`` and ``.ignore`` files."""

    def __init__(self, root: str | Path) -> None:
        lines: list[str] = [".git/"]
        for name in IGNORE_FILES:
            path = Path(root) / name
            try:
                lines.extend(path.read_text(encoding="utf-8").splitlines())
            except OSError:
                continue
        self._spec = pathspec.GitIgnoreSpec.from_lines(lines)

    def ignored(self, rel: str, is_dir: bool = False) -> bool:
        """True when the path (a directory when ``is_dir``) is excluded."""
        probe = rel + "/" if is_dir and not rel.endswith("/") else rel
        return self._spec.match_file(probe)
