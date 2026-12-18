"""One test per edge and per refused pair of the workspace and trust machines."""

from __future__ import annotations

import pytest
from glebe_connector import lifecycle, trust
from glebe_connector.errors import (
    WORKSPACE_STATE_ILLEGAL,
    WORKSPACE_TRUST_STATE_ILLEGAL,
    Refusal,
)
from glebe_connector.models import Event, State, Trust, TrustEvent
from support import ontology


# spec: RM-WORKSPACE-HOST-R001.1
@pytest.mark.parametrize(
    ("source", "event", "target"),
    [(s, e, t) for (s, e), t in lifecycle.EDGES.items()],
    ids=[f"{s.name}-{e.name}" for (s, e) in lifecycle.EDGES],
)
def test_workspace_edge(source, event, target):
    assert lifecycle.transition(source, event) is target


# spec: RM-WORKSPACE-HOST-R001.1
@pytest.mark.parametrize(
    ("source", "event"),
    [(s, e) for s in State for e in Event if (s, e) not in lifecycle.EDGES],
    ids=[
        f"{s.name}-{e.name}"
        for s in State
        for e in Event
        if (s, e) not in lifecycle.EDGES
    ],
)
def test_workspace_refusal_of_every_other_pair(source, event):
    with pytest.raises(Refusal) as refused:
        lifecycle.transition(source, event)
    assert refused.value.code == WORKSPACE_STATE_ILLEGAL


# spec: RM-WORKSPACE-HOST-R005.1
@pytest.mark.parametrize(
    ("source", "event", "target"),
    [
        (Trust.UNTRUSTED, TrustEvent.GRANT, Trust.TRUSTED),
        (Trust.TRUSTED, TrustEvent.REVOKE, Trust.UNTRUSTED),
        (Trust.TRUSTED, TrustEvent.HOST_CHANGED, Trust.UNTRUSTED),
    ],
    ids=["untrusted_grant", "trusted_revoke", "trusted_host_changed"],
)
def test_trust_edge(source, event, target):
    assert trust.trust_transition(source, event) is target


# spec: RM-WORKSPACE-HOST-R005.1
@pytest.mark.parametrize(
    ("source", "event"),
    [
        (Trust.UNTRUSTED, TrustEvent.REVOKE),
        (Trust.UNTRUSTED, TrustEvent.HOST_CHANGED),
        (Trust.TRUSTED, TrustEvent.GRANT),
    ],
    ids=["untrusted_revoke", "untrusted_host_changed", "trusted_grant"],
)
def test_trust_refusal_of_every_other_pair(source, event):
    with pytest.raises(Refusal) as refused:
        trust.trust_transition(source, event)
    assert refused.value.code == WORKSPACE_TRUST_STATE_ILLEGAL


# spec: RM-WORKSPACE-HOST-R005.1
def test_each_machine_starts_in_its_declared_initial_state():
    assert lifecycle.INITIAL is State.ABSENT
    assert trust.INITIAL is Trust.UNTRUSTED


# spec: RM-WORKSPACE-HOST-R001.1
def test_the_ontology_declares_the_workspace_machine_of_the_code():
    states, edges = ontology.declared("WorkspaceMachine")
    assert states == {s.value for s in State}
    assert edges == {
        (s.value, e.value, t.value) for (s, e), t in lifecycle.EDGES.items()
    }


# spec: RM-WORKSPACE-HOST-R005.1
def test_the_ontology_declares_the_trust_machine_of_the_code():
    states, edges = ontology.declared("TrustMachine")
    assert states == {s.value for s in Trust}
    assert edges == {
        (s.value, e.value, t.value) for (s, e), t in trust.TRUST_EDGES.items()
    }
