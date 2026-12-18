"""The edge tables of the specification."""

from __future__ import annotations

from pathlib import Path

SPEC = (
    Path(__file__).resolve().parents[4]
    / "specs"
    / "workspace-processes"
    / "data-model.md"
)


def table(machine: str) -> set[tuple[str, str, str]]:
    """The edges of the ``## State machine: <machine>`` table of the specification."""
    text = SPEC.read_text()
    section = text.split(f"## State machine: {machine}", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("| ")]
    cells = [[c.strip() for c in row.strip("|").split("|")] for row in rows[1:]]
    return {(a, e, b) for a, e, b in cells}
