"""RM-GOVERNANCE-R015: the written continuous review-and-merge protocol."""

from pathlib import Path

import pytest

AGENTS = Path(__file__).resolve().parents[1] / "AGENTS.md"


@pytest.mark.spec("RM-GOVERNANCE-R015")
def test_protocol_names_review_merge_notify_rebase_in_order():
    text = AGENTS.read_text(encoding="utf-8")
    start = text.index("### Continuous review and merge")
    section = text[start : text.index("\n## ", start)].lower()
    positions = [
        section.index(f"**{word}**") for word in ("review", "merge", "notify", "rebase")
    ]
    assert positions == sorted(positions)
    assert "batch" in section
