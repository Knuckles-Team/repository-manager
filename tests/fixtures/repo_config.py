"""In-process repo-local git config reads/writes for disposable test fixtures.

``git config <key> <value>`` is one subprocess per key, and the fixture
builders in this package set two to four keys per disposable repository
right after ``git init``. Under host contention those spawns dominate the
fixture setup cost. The helpers here write and read the same repo-local
``.git/config`` entries in-process, so a fixture repository's git spawn
count drops to init/add/commit while every later git invocation resolves
exactly the values ``git config`` would have written.

The writer emits the same format git itself uses (``[section]`` headers
with tab-indented ``key = value`` lines) and only ever appends a missing
section or replaces/inserts the targeted keys, leaving every other entry
byte-identical.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path


def _config_path(repo: Path) -> Path:
    return repo / ".git" / "config"


def _section_bounds(lines: list[str], section: str) -> tuple[int, int]:
    """Return ``[start, end)`` line indices of ``[section]``'s block.

    The block runs from the header line to the next header line (or end of
    file). ``(-1, -1)`` means the section is absent. Subsection headers
    like ``[branch "main"]`` do not match an exact ``[section]`` header.
    """
    header = f"[{section}]"
    start: int | None = None
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped == header:
            start = index
        elif start is not None and stripped.startswith("["):
            return start, index
    if start is None:
        return -1, -1
    return start, len(lines)


def _key_line_matches(stripped: str, key: str) -> bool:
    return stripped == key or stripped.startswith(f"{key} ") or stripped.startswith(f"{key}=")


def _split_key(dotted: str) -> tuple[str, str]:
    section, separator, key = dotted.partition(".")
    if not separator or not section or not key:
        raise ValueError(f"config key needs a 'section.key' shape: {dotted!r}")
    return section, key


def write_local_config(repo: Path, updates: Mapping[str, str]) -> None:
    """Set repo-local ``section.key`` values, as ``git config <key> <value>`` would.

    Each key is written into its section block: an existing entry for the
    key is replaced, a missing key is inserted at the end of its section,
    and a missing section is appended. Values are written unquoted, which
    is valid git config syntax for the plain values fixtures use.
    """
    path = _config_path(repo)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    for dotted, value in updates.items():
        section, key = _split_key(dotted)
        start, end = _section_bounds(lines, section)
        entry = f"\t{key} = {value}"
        if start < 0:
            lines.extend((f"[{section}]", entry))
            continue
        target = next(
            (
                index
                for index in range(start + 1, end)
                if _key_line_matches(lines[index].strip(), key)
            ),
            None,
        )
        if target is None:
            lines.insert(end, entry)
        else:
            lines[target] = entry
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_local_config(repo: Path, key: str) -> str | None:
    """Return the repo-local value git would resolve for ``section.key``.

    Mirrors ``git config --get`` restricted to the repo-local file (the
    fixtures' isolation env already excludes the global/system files);
    the last matching entry wins, as in git. ``None`` when unset.
    """
    path = _config_path(repo)
    if not path.exists():
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    section, _ = _split_key(key)
    start, end = _section_bounds(lines, section)
    if start < 0:
        return None
    value: str | None = None
    for index in range(start + 1, end):
        stripped = lines[index].strip()
        if _key_line_matches(stripped, key.partition(".")[2]):
            _, separator, raw = stripped.partition("=")
            value = raw.strip() if separator else "true"
    return value
