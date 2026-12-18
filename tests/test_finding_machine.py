"""The finding machine: a test per edge and per refused pair, and the job projection."""

from __future__ import annotations

import pytest

from repository_manager.development.contracts.documentation import (
    FINDING_EDGES,
    DocumentationFinding,
    FindingEvent,
    FindingLifecycle,
    FindingRefusal,
    RuleReference,
    accept_finding,
    finding_transition,
    supersede_finding,
)

pytestmark = pytest.mark.spec("RM-GOVERNANCE-R041.4")

S = FindingLifecycle
V = FindingEvent


@pytest.mark.parametrize(
    ("source", "event", "target"),
    [
        (S.OPEN, V.VANISH, S.RESOLVED),
        (S.OPEN, V.ACCEPT, S.ACCEPTED),
        (S.OPEN, V.SUPERSEDE, S.SUPERSEDED),
        (S.RESOLVED, V.REAPPEAR, S.OPEN),
        (S.ACCEPTED, V.SUPERSEDE, S.SUPERSEDED),
    ],
    ids=[
        "open_vanish",
        "open_accept",
        "open_supersede",
        "resolved_reappear",
        "accepted_supersede",
    ],
)
def test_finding_edge(source, event, target):
    assert finding_transition(source, event) is target


@pytest.mark.parametrize(
    ("source", "event"),
    [
        (S.OPEN, V.REAPPEAR),
        (S.ACCEPTED, V.VANISH),
        (S.ACCEPTED, V.REAPPEAR),
        (S.ACCEPTED, V.ACCEPT),
        (S.RESOLVED, V.VANISH),
        (S.RESOLVED, V.ACCEPT),
        (S.RESOLVED, V.SUPERSEDE),
        (S.SUPERSEDED, V.VANISH),
        (S.SUPERSEDED, V.REAPPEAR),
        (S.SUPERSEDED, V.ACCEPT),
        (S.SUPERSEDED, V.SUPERSEDE),
    ],
    ids=[
        "open_reappear",
        "accepted_vanish",
        "accepted_reappear",
        "accepted_accept",
        "resolved_vanish",
        "resolved_accept",
        "resolved_supersede",
        "superseded_vanish",
        "superseded_reappear",
        "superseded_accept",
        "superseded_supersede",
    ],
)
def test_finding_refusal_of_every_other_pair(source, event):
    with pytest.raises(FindingRefusal) as refusal:
        finding_transition(source, event)
    assert refusal.value.code == "FINDING_STATE_ILLEGAL"


def _finding(state: FindingLifecycle) -> DocumentationFinding:
    return DocumentationFinding(
        "id", RuleReference("r", "1", "o"), "a.md", "s", "m", state, "rev1", "rev1", 1
    )


def test_a_reviewer_accepts_and_supersedes_and_a_resolved_finding_cannot_be_accepted():
    accepted = accept_finding(_finding(S.OPEN))
    assert accepted.lifecycle is S.ACCEPTED
    assert supersede_finding(accepted).lifecycle is S.SUPERSEDED
    assert supersede_finding(_finding(S.OPEN)).lifecycle is S.SUPERSEDED
    with pytest.raises(FindingRefusal):
        accept_finding(_finding(S.RESOLVED))
    with pytest.raises(FindingRefusal):
        supersede_finding(_finding(S.SUPERSEDED))


def test_the_table_has_five_edges_and_superseded_takes_no_event():
    assert len(FINDING_EDGES) == 5
    assert not [pair for pair in FINDING_EDGES if pair[0] is S.SUPERSEDED]
