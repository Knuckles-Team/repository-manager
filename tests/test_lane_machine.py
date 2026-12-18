"""The lane machine: one test per edge, one per refused pair, and one table for every registry."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import cast

import pytest
from rdflib.term import Node

from repository_manager import lane_record, native_lane_authority
from repository_manager.development import enums, transitions
from repository_manager.lane_record import (
    LaneEvent,
    LaneLifecycleState,
    LaneTransitionError,
    lane_event,
    lane_transition,
)
from repository_manager.lane_registry import (
    FakeDurableLaneAuthority,
    LaneConflictError,
    LaneRegistry,
)

pytestmark = pytest.mark.spec("RM-GOVERNANCE-R041.1")


@pytest.mark.parametrize(
    ("source", "event", "target"),
    [
        (LaneLifecycleState.ALLOCATING, LaneEvent.ACTIVATE, LaneLifecycleState.ACTIVE),
        (
            LaneLifecycleState.ALLOCATING,
            LaneEvent.HEARTBEAT,
            LaneLifecycleState.ALLOCATING,
        ),
        (LaneLifecycleState.ALLOCATING, LaneEvent.ABORT, LaneLifecycleState.ABORTED),
        (LaneLifecycleState.ALLOCATING, LaneEvent.EXPIRE, LaneLifecycleState.EXPIRED),
        (LaneLifecycleState.ACTIVE, LaneEvent.HEARTBEAT, LaneLifecycleState.ACTIVE),
        (LaneLifecycleState.ACTIVE, LaneEvent.SUBMIT, LaneLifecycleState.SUBMITTED),
        (LaneLifecycleState.ACTIVE, LaneEvent.FINISH, LaneLifecycleState.LANDED),
        (LaneLifecycleState.ACTIVE, LaneEvent.ABORT, LaneLifecycleState.ABORTED),
        (LaneLifecycleState.ACTIVE, LaneEvent.EXPIRE, LaneLifecycleState.EXPIRED),
        (
            LaneLifecycleState.ACTIVE,
            LaneEvent.QUARANTINE,
            LaneLifecycleState.QUARANTINED,
        ),
        (
            LaneLifecycleState.SUBMITTED,
            LaneEvent.HEARTBEAT,
            LaneLifecycleState.SUBMITTED,
        ),
        (LaneLifecycleState.SUBMITTED, LaneEvent.FINISH, LaneLifecycleState.LANDED),
        (LaneLifecycleState.SUBMITTED, LaneEvent.REJECT, LaneLifecycleState.REJECTED),
        (LaneLifecycleState.SUBMITTED, LaneEvent.ABORT, LaneLifecycleState.ABORTED),
        (LaneLifecycleState.SUBMITTED, LaneEvent.EXPIRE, LaneLifecycleState.EXPIRED),
        (
            LaneLifecycleState.SUBMITTED,
            LaneEvent.QUARANTINE,
            LaneLifecycleState.QUARANTINED,
        ),
        (
            LaneLifecycleState.EXPIRED,
            LaneEvent.QUARANTINE,
            LaneLifecycleState.QUARANTINED,
        ),
        (
            LaneLifecycleState.OBSERVED_LEGACY,
            LaneEvent.ADOPT,
            LaneLifecycleState.ACTIVE,
        ),
    ],
    ids=[
        "allocating_activate",
        "allocating_heartbeat",
        "allocating_abort",
        "allocating_expire",
        "active_heartbeat",
        "active_submit",
        "active_finish",
        "active_abort",
        "active_expire",
        "active_quarantine",
        "submitted_heartbeat",
        "submitted_finish",
        "submitted_reject",
        "submitted_abort",
        "submitted_expire",
        "submitted_quarantine",
        "expired_quarantine",
        "observed_legacy_adopt",
    ],
)
def test_lane_edge(source, event, target):
    assert lane_transition(source, event) is target


@pytest.mark.parametrize(
    ("source", "event"),
    [
        (LaneLifecycleState.ALLOCATING, LaneEvent.SUBMIT),
        (LaneLifecycleState.ALLOCATING, LaneEvent.FINISH),
        (LaneLifecycleState.ALLOCATING, LaneEvent.REJECT),
        (LaneLifecycleState.ALLOCATING, LaneEvent.QUARANTINE),
        (LaneLifecycleState.ALLOCATING, LaneEvent.ADOPT),
        (LaneLifecycleState.ACTIVE, LaneEvent.ACTIVATE),
        (LaneLifecycleState.ACTIVE, LaneEvent.REJECT),
        (LaneLifecycleState.ACTIVE, LaneEvent.ADOPT),
        (LaneLifecycleState.SUBMITTED, LaneEvent.ACTIVATE),
        (LaneLifecycleState.SUBMITTED, LaneEvent.SUBMIT),
        (LaneLifecycleState.SUBMITTED, LaneEvent.ADOPT),
        (LaneLifecycleState.LANDED, LaneEvent.ACTIVATE),
        (LaneLifecycleState.LANDED, LaneEvent.HEARTBEAT),
        (LaneLifecycleState.LANDED, LaneEvent.SUBMIT),
        (LaneLifecycleState.LANDED, LaneEvent.FINISH),
        (LaneLifecycleState.LANDED, LaneEvent.REJECT),
        (LaneLifecycleState.LANDED, LaneEvent.ABORT),
        (LaneLifecycleState.LANDED, LaneEvent.EXPIRE),
        (LaneLifecycleState.LANDED, LaneEvent.QUARANTINE),
        (LaneLifecycleState.LANDED, LaneEvent.ADOPT),
        (LaneLifecycleState.ABORTED, LaneEvent.ACTIVATE),
        (LaneLifecycleState.ABORTED, LaneEvent.HEARTBEAT),
        (LaneLifecycleState.ABORTED, LaneEvent.SUBMIT),
        (LaneLifecycleState.ABORTED, LaneEvent.FINISH),
        (LaneLifecycleState.ABORTED, LaneEvent.REJECT),
        (LaneLifecycleState.ABORTED, LaneEvent.ABORT),
        (LaneLifecycleState.ABORTED, LaneEvent.EXPIRE),
        (LaneLifecycleState.ABORTED, LaneEvent.QUARANTINE),
        (LaneLifecycleState.ABORTED, LaneEvent.ADOPT),
        (LaneLifecycleState.REJECTED, LaneEvent.ACTIVATE),
        (LaneLifecycleState.REJECTED, LaneEvent.HEARTBEAT),
        (LaneLifecycleState.REJECTED, LaneEvent.SUBMIT),
        (LaneLifecycleState.REJECTED, LaneEvent.FINISH),
        (LaneLifecycleState.REJECTED, LaneEvent.REJECT),
        (LaneLifecycleState.REJECTED, LaneEvent.ABORT),
        (LaneLifecycleState.REJECTED, LaneEvent.EXPIRE),
        (LaneLifecycleState.REJECTED, LaneEvent.QUARANTINE),
        (LaneLifecycleState.REJECTED, LaneEvent.ADOPT),
        (LaneLifecycleState.EXPIRED, LaneEvent.ACTIVATE),
        (LaneLifecycleState.EXPIRED, LaneEvent.HEARTBEAT),
        (LaneLifecycleState.EXPIRED, LaneEvent.SUBMIT),
        (LaneLifecycleState.EXPIRED, LaneEvent.FINISH),
        (LaneLifecycleState.EXPIRED, LaneEvent.REJECT),
        (LaneLifecycleState.EXPIRED, LaneEvent.ABORT),
        (LaneLifecycleState.EXPIRED, LaneEvent.EXPIRE),
        (LaneLifecycleState.EXPIRED, LaneEvent.ADOPT),
        (LaneLifecycleState.QUARANTINED, LaneEvent.ACTIVATE),
        (LaneLifecycleState.QUARANTINED, LaneEvent.HEARTBEAT),
        (LaneLifecycleState.QUARANTINED, LaneEvent.SUBMIT),
        (LaneLifecycleState.QUARANTINED, LaneEvent.FINISH),
        (LaneLifecycleState.QUARANTINED, LaneEvent.REJECT),
        (LaneLifecycleState.QUARANTINED, LaneEvent.ABORT),
        (LaneLifecycleState.QUARANTINED, LaneEvent.EXPIRE),
        (LaneLifecycleState.QUARANTINED, LaneEvent.QUARANTINE),
        (LaneLifecycleState.QUARANTINED, LaneEvent.ADOPT),
        (LaneLifecycleState.OBSERVED_LEGACY, LaneEvent.ACTIVATE),
        (LaneLifecycleState.OBSERVED_LEGACY, LaneEvent.HEARTBEAT),
        (LaneLifecycleState.OBSERVED_LEGACY, LaneEvent.SUBMIT),
        (LaneLifecycleState.OBSERVED_LEGACY, LaneEvent.FINISH),
        (LaneLifecycleState.OBSERVED_LEGACY, LaneEvent.REJECT),
        (LaneLifecycleState.OBSERVED_LEGACY, LaneEvent.ABORT),
        (LaneLifecycleState.OBSERVED_LEGACY, LaneEvent.EXPIRE),
        (LaneLifecycleState.OBSERVED_LEGACY, LaneEvent.QUARANTINE),
    ],
    ids=[
        "allocating_submit",
        "allocating_finish",
        "allocating_reject",
        "allocating_quarantine",
        "allocating_adopt",
        "active_activate",
        "active_reject",
        "active_adopt",
        "submitted_activate",
        "submitted_submit",
        "submitted_adopt",
        "landed_activate",
        "landed_heartbeat",
        "landed_submit",
        "landed_finish",
        "landed_reject",
        "landed_abort",
        "landed_expire",
        "landed_quarantine",
        "landed_adopt",
        "aborted_activate",
        "aborted_heartbeat",
        "aborted_submit",
        "aborted_finish",
        "aborted_reject",
        "aborted_abort",
        "aborted_expire",
        "aborted_quarantine",
        "aborted_adopt",
        "rejected_activate",
        "rejected_heartbeat",
        "rejected_submit",
        "rejected_finish",
        "rejected_reject",
        "rejected_abort",
        "rejected_expire",
        "rejected_quarantine",
        "rejected_adopt",
        "expired_activate",
        "expired_heartbeat",
        "expired_submit",
        "expired_finish",
        "expired_reject",
        "expired_abort",
        "expired_expire",
        "expired_adopt",
        "quarantined_activate",
        "quarantined_heartbeat",
        "quarantined_submit",
        "quarantined_finish",
        "quarantined_reject",
        "quarantined_abort",
        "quarantined_expire",
        "quarantined_quarantine",
        "quarantined_adopt",
        "observed_legacy_activate",
        "observed_legacy_heartbeat",
        "observed_legacy_submit",
        "observed_legacy_finish",
        "observed_legacy_reject",
        "observed_legacy_abort",
        "observed_legacy_expire",
        "observed_legacy_quarantine",
    ],
)
def test_lane_refusal_of_every_other_pair(source, event):
    with pytest.raises(LaneTransitionError):
        lane_transition(source, event)


def test_an_expired_lane_is_live_until_it_is_quarantined():
    assert LaneLifecycleState.EXPIRED in lane_record.ACTIVE_STATES
    assert lane_transition(LaneLifecycleState.EXPIRED, LaneEvent.QUARANTINE) is (
        LaneLifecycleState.QUARANTINED
    )
    with pytest.raises(LaneTransitionError):
        lane_transition(LaneLifecycleState.EXPIRED, LaneEvent.HEARTBEAT)


def test_a_target_names_the_event_that_reaches_it_and_an_unknown_operation_refuses():
    submitted = LaneLifecycleState.SUBMITTED
    assert (
        lane_event(submitted, "finish", LaneLifecycleState.REJECTED) is LaneEvent.REJECT
    )
    with pytest.raises(LaneTransitionError):
        lane_event(LaneLifecycleState.ACTIVE, "bogus")
    with pytest.raises(LaneTransitionError):
        lane_event(LaneLifecycleState.ACTIVE, "finish", LaneLifecycleState.REJECTED)


def test_both_registries_and_the_native_authority_share_one_table():
    assert enums.LaneState is LaneLifecycleState
    moves = {
        (source, target)
        for (source, _), target in lane_record.LANE_EDGES.items()
        if source != target
    }
    derived = {
        (source, target)
        for source, targets in transitions._lane_transitions().items()
        for target in targets
    }
    assert derived == moves
    assert not hasattr(LaneRegistry, "_legal")
    assert not hasattr(FakeDurableLaneAuthority, "_legal")
    assert not hasattr(
        native_lane_authority.NativeLaneAuthority, "_resolve_transition_target"
    )


def test_an_unmapped_hold_state_is_refused():
    table = native_lane_authority.HOLD_STATE_MAP
    assert set(table.values()) <= set(LaneLifecycleState)
    assert "invented" not in table
    assert table["released"] is LaneLifecycleState.LANDED


def test_one_live_lane_per_branch_under_concurrent_allocate(tmp_path: Path):
    registry = LaneRegistry(":memory:", authority=FakeDurableLaneAuthority())
    outcomes: list[str] = []

    def allocate(index: int) -> None:
        try:
            registry.allocate(
                tmp_path,
                "feature/one",
                tmp_path / f"lane-{index}",
                owner_id=f"agent:{index}",
                session_id="session",
                host_id="host",
                request_id=f"request:{index}",
                predicted_disk_bytes=10,
                disk_budget_bytes=10,
            )
            outcomes.append("won")
        except LaneConflictError:
            outcomes.append("conflict")

    threads = [threading.Thread(target=allocate, args=(n,)) for n in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(outcomes) == ["conflict"] * 5 + ["won"]
    live = [r for r in registry.list_records() if r.state in lane_record.ACTIVE_STATES]
    assert len(live) == 1


def test_the_ontology_declares_the_lane_machine_of_the_code():
    from importlib import resources

    from rdflib import Graph, Namespace

    core = Namespace("https://knuckles-team.github.io/ontology/core#")
    pack = Namespace(
        "https://knuckles-team.github.io/ontology/connector/repository-manager#"
    )
    graph = Graph().parse(
        str(resources.files("repository_manager") / "ontology" / "repository.ttl"),
        format="turtle",
    )
    machine = pack["LaneMachine"]
    stored = {
        s: str(graph.value(s, core.storedForm))
        for s in graph.objects(machine, core.hasState)
    }
    declared = {
        (
            stored[cast(Node, graph.value(edge, core.fromState))],
            str(graph.value(graph.value(edge, core.firedBy), core.storedForm)),
            stored[cast(Node, graph.value(edge, core.toState))],
        )
        for edge in graph.subjects(core.fromState, None)
        if graph.value(edge, core.fromState) in stored
    }
    assert set(stored.values()) == {state.value for state in LaneLifecycleState}
    assert declared == {
        (source.value, event.value, target.value)
        for (source, event), target in lane_record.LANE_EDGES.items()
    }
    assert str(
        graph.value(graph.value(machine, core.initialState), core.storedForm)
    ) == (lane_record.INITIAL.value)
