"""The checkout lease machine: one test per edge, one per refused pair, and the stored state."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from repository_manager import checkout_lease
from repository_manager.checkout_lease import (
    LeaseEvent,
    LeaseLedger,
    LeaseState,
    lease_transition,
)
from repository_manager.workspace_checkout import AllocateRequest
from repository_manager.workspace_refusal import (
    WORKSPACE_STATE_ILLEGAL,
    WorkspaceRefusal,
)
from tests import workspace_fixtures as fx

pytestmark = pytest.mark.spec("RM-GOVERNANCE-R040.4")


@pytest.mark.parametrize(
    ("source", "event", "target"),
    [
        (LeaseState.ABSENT, LeaseEvent.ALLOCATE, LeaseState.LEASED),
        (LeaseState.LEASED, LeaseEvent.HEARTBEAT, LeaseState.LEASED),
        (LeaseState.LEASED, LeaseEvent.RELEASE_CLEAN, LeaseState.RELEASED),
        (LeaseState.LEASED, LeaseEvent.RELEASE_DIRTY, LeaseState.RETAINED),
        (LeaseState.LEASED, LeaseEvent.EXPIRE, LeaseState.EXPIRED),
        (LeaseState.RETAINED, LeaseEvent.HEARTBEAT, LeaseState.LEASED),
        (LeaseState.RETAINED, LeaseEvent.RELEASE_CLEAN, LeaseState.RELEASED),
        (LeaseState.RETAINED, LeaseEvent.RELEASE_DIRTY, LeaseState.RETAINED),
        (LeaseState.RETAINED, LeaseEvent.EXPIRE, LeaseState.EXPIRED),
    ],
    ids=[
        "absent_allocate",
        "leased_heartbeat",
        "leased_release_clean",
        "leased_release_dirty",
        "leased_expire",
        "retained_heartbeat",
        "retained_release_clean",
        "retained_release_dirty",
        "retained_expire",
    ],
)
def test_lease_edge(
    source: LeaseState, event: LeaseEvent, target: LeaseState
) -> None:
    assert lease_transition(source, event) is target


@pytest.mark.parametrize(
    ("source", "event"),
    [
        (LeaseState.ABSENT, LeaseEvent.HEARTBEAT),
        (LeaseState.ABSENT, LeaseEvent.RELEASE_CLEAN),
        (LeaseState.ABSENT, LeaseEvent.RELEASE_DIRTY),
        (LeaseState.ABSENT, LeaseEvent.EXPIRE),
        (LeaseState.LEASED, LeaseEvent.ALLOCATE),
        (LeaseState.RETAINED, LeaseEvent.ALLOCATE),
        (LeaseState.EXPIRED, LeaseEvent.ALLOCATE),
        (LeaseState.EXPIRED, LeaseEvent.HEARTBEAT),
        (LeaseState.EXPIRED, LeaseEvent.RELEASE_CLEAN),
        (LeaseState.EXPIRED, LeaseEvent.RELEASE_DIRTY),
        (LeaseState.EXPIRED, LeaseEvent.EXPIRE),
        (LeaseState.RELEASED, LeaseEvent.ALLOCATE),
        (LeaseState.RELEASED, LeaseEvent.HEARTBEAT),
        (LeaseState.RELEASED, LeaseEvent.RELEASE_CLEAN),
        (LeaseState.RELEASED, LeaseEvent.RELEASE_DIRTY),
        (LeaseState.RELEASED, LeaseEvent.EXPIRE),
    ],
    ids=[
        "absent_heartbeat",
        "absent_release_clean",
        "absent_release_dirty",
        "absent_expire",
        "leased_allocate",
        "retained_allocate",
        "expired_allocate",
        "expired_heartbeat",
        "expired_release_clean",
        "expired_release_dirty",
        "expired_expire",
        "released_allocate",
        "released_heartbeat",
        "released_release_clean",
        "released_release_dirty",
        "released_expire",
    ],
)
def test_lease_refusal_of_every_other_pair(
    source: LeaseState, event: LeaseEvent
) -> None:
    with pytest.raises(WorkspaceRefusal) as refused:
        lease_transition(source, event)
    assert refused.value.code == WORKSPACE_STATE_ILLEGAL


def test_the_edges_and_refusals_cover_every_state_and_event_pair() -> None:
    assert len(checkout_lease.EDGES) == 9
    assert checkout_lease.INITIAL is LeaseState.ABSENT
    assert set(checkout_lease.TERMINALS) == {LeaseState.RELEASED, LeaseState.EXPIRED}
    assert all(
        (state, event) not in checkout_lease.EDGES
        for state in checkout_lease.TERMINALS
        for event in LeaseEvent
    )


def test_the_ledger_stores_the_state_and_refuses_an_illegal_event(
    tmp_path: Path,
) -> None:
    ledger = LeaseLedger(str(tmp_path / "ledger" / "leases.sqlite"))
    assert ledger.get("c1") is LeaseState.ABSENT
    assert ledger.apply("c1", LeaseEvent.ALLOCATE) is LeaseState.LEASED
    assert LeaseLedger(str(tmp_path / "ledger" / "leases.sqlite")).get("c1") is (
        LeaseState.LEASED
    )
    with pytest.raises(WorkspaceRefusal):
        ledger.apply("c1", LeaseEvent.ALLOCATE)
    assert ledger.get("c1") is LeaseState.LEASED


class _Clock:
    def __init__(self) -> None:
        self.now = datetime.now(UTC)

    def __call__(self) -> datetime:
        return self.now


def _request() -> AllocateRequest:
    return AllocateRequest(
        tenant="acme",
        principal="alice",
        repository="proj",
        branch="feat/lease",
        base="main",
        location="local",
        lease_ttl_s=600,
        idempotency_key="lease-key",
    )


def test_an_allocated_lease_is_leased_and_a_heartbeat_keeps_it(
    tmp_path: Path,
) -> None:
    clock = _Clock()
    service = fx.make_service(tmp_path, fx.make_repository(tmp_path), clock=clock)
    first = service.allocate(_request())
    assert service.leases.get(first["checkout_id"]) is LeaseState.LEASED
    service.heartbeat(first["checkout_id"], first["fence_token"], "acme")
    assert service.leases.get(first["checkout_id"]) is LeaseState.LEASED


def test_a_clean_release_ends_released_and_a_second_release_refuses(
    tmp_path: Path,
) -> None:
    service = fx.make_service(tmp_path, fx.make_repository(tmp_path))
    first = service.allocate(_request())
    answer = service.release(first["checkout_id"], first["fence_token"], "acme")
    assert answer["removed"] is True
    assert service.leases.get(first["checkout_id"]) is LeaseState.RELEASED
    with pytest.raises(WorkspaceRefusal) as refused:
        service.heartbeat(first["checkout_id"], first["fence_token"], "acme")
    assert refused.value.code == WORKSPACE_STATE_ILLEGAL


def test_a_dirty_release_is_retained_and_a_heartbeat_resumes_the_lease(
    tmp_path: Path,
) -> None:
    service = fx.make_service(tmp_path, fx.make_repository(tmp_path))
    first = service.allocate(_request())
    (Path(first["path"]) / "a.txt").write_text("unsaved work\n")
    answer = service.release(first["checkout_id"], first["fence_token"], "acme")
    assert answer["removed"] is False and "recovery_anchor" in answer
    assert service.leases.get(first["checkout_id"]) is LeaseState.RETAINED
    service.heartbeat(first["checkout_id"], first["fence_token"], "acme")
    assert service.leases.get(first["checkout_id"]) is LeaseState.LEASED


def test_a_lease_past_its_deadline_expires_and_then_refuses_every_event(
    tmp_path: Path,
) -> None:
    clock = _Clock()
    service = fx.make_service(tmp_path, fx.make_repository(tmp_path), clock=clock)
    first = service.allocate(replace(_request(), lease_ttl_s=60))
    clock.now += timedelta(seconds=61)
    with pytest.raises(WorkspaceRefusal) as refused:
        service.heartbeat(first["checkout_id"], first["fence_token"], "acme")
    assert refused.value.code == WORKSPACE_STATE_ILLEGAL
    assert service.leases.get(first["checkout_id"]) is LeaseState.EXPIRED
    with pytest.raises(WorkspaceRefusal):
        service.release(first["checkout_id"], first["fence_token"], "acme")


def test_the_sweep_expires_every_due_lease_and_only_those(tmp_path: Path) -> None:
    clock = _Clock()
    service = fx.make_service(tmp_path, fx.make_repository(tmp_path), clock=clock)
    due = service.allocate(replace(_request(), lease_ttl_s=60))
    later = service.allocate(
        replace(_request(), branch="feat/other", idempotency_key="other", lease_ttl_s=3000)
    )
    clock.now += timedelta(seconds=120)
    assert service.expire_due() == (due["checkout_id"],)
    assert service.leases.get(later["checkout_id"]) is LeaseState.LEASED
    assert service.expire_due() == ()


def _machine_edges(graph, machine: str) -> set[tuple[str, str, str]]:
    from rdflib import Namespace, URIRef

    core = Namespace("https://knuckles-team.github.io/ontology/core#")
    pack = Namespace("https://knuckles-team.github.io/ontology/connector/repository-manager#")
    stored = {
        s: str(graph.value(s, core.storedForm)) for s in graph.objects(machine, core.hasState)
    }
    edges = set()
    for transition in graph.subjects(core.fromState, None):
        source = graph.value(transition, core.fromState)
        if source not in stored:
            continue
        event = graph.value(transition, core.firedBy)
        label = str(graph.value(event, URIRef("http://www.w3.org/2000/01/rdf-schema#label")))
        edges.add((stored[source], label.rsplit(" ", 1)[1], stored[graph.value(transition, core.toState)]))
    return edges


def test_the_ontology_declares_the_same_lease_machine_as_the_code() -> None:
    from rdflib import Graph, Namespace

    core = Namespace("https://knuckles-team.github.io/ontology/core#")
    pack = Namespace("https://knuckles-team.github.io/ontology/connector/repository-manager#")
    graph = Graph().parse(
        Path(checkout_lease.__file__).parent / "ontology" / "repository.ttl"
    )
    machine = pack.CheckoutLeaseMachine
    assert (machine, core.initialState, pack.CheckoutLeaseMachine_Absent) in graph
    assert {str(graph.value(s, core.storedForm)) for s in graph.objects(machine, core.hasState)} == {
        state.value for state in LeaseState
    }
    assert _machine_edges(graph, machine) == {
        (source.value, event.value, target.value)
        for (source, event), target in checkout_lease.EDGES.items()
    }
    for event, guard in checkout_lease.GUARDS.items():
        assert (pack[f"CheckoutLeaseMachine_Guard_{guard}"], None, None) in graph
        assert event in LeaseEvent
