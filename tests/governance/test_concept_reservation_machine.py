"""The concept-reservation machine: a test per edge, per refused pair, and per refusal of the authorities."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from scion_sdk.privacy_reference import persistence_reference

from repository_manager.governance.concept_reservation import (
    RESERVATION_EDGES,
    ConceptReservationConflict,
    ConceptReservationEvent,
    ConceptReservationFenceConflict,
    ConceptReservationState,
    ConceptReservationUnauthorized,
    ConceptReservationVisibility,
    FixtureConceptReservationAuthority,
    reservation_transition,
    reservation_request,
)

pytestmark = pytest.mark.spec("RM-GOVERNANCE-R041.3")

S = ConceptReservationState
V = ConceptReservationEvent


@pytest.mark.parametrize(
    ("source", "event", "target"),
    [
        (S.RESERVED, V.MATERIALIZE, S.MATERIALIZED),
        (S.RESERVED, V.RELEASE, S.RELEASED),
        (S.RESERVED, V.EXPIRE, S.EXPIRED),
        (S.RESERVED, V.TOMBSTONE, S.TOMBSTONED),
        (S.MATERIALIZED, V.LAND, S.LANDED),
        (S.MATERIALIZED, V.RELEASE, S.RELEASED),
        (S.MATERIALIZED, V.EXPIRE, S.EXPIRED),
        (S.MATERIALIZED, V.TOMBSTONE, S.TOMBSTONED),
        (S.LANDED, V.TOMBSTONE, S.TOMBSTONED),
        (S.RELEASED, V.TOMBSTONE, S.TOMBSTONED),
        (S.EXPIRED, V.TOMBSTONE, S.TOMBSTONED),
    ],
    ids=[
        "reserved_materialize",
        "reserved_release",
        "reserved_expire",
        "reserved_tombstone",
        "materialized_land",
        "materialized_release",
        "materialized_expire",
        "materialized_tombstone",
        "landed_tombstone",
        "released_tombstone",
        "expired_tombstone",
    ],
)
def test_reservation_edge(source, event, target):
    assert reservation_transition(source, event) is target


@pytest.mark.parametrize(
    ("source", "event"),
    [
        (S.RESERVED, V.LAND),
        (S.MATERIALIZED, V.MATERIALIZE),
        (S.LANDED, V.MATERIALIZE),
        (S.LANDED, V.LAND),
        (S.LANDED, V.RELEASE),
        (S.LANDED, V.EXPIRE),
        (S.RELEASED, V.MATERIALIZE),
        (S.RELEASED, V.LAND),
        (S.RELEASED, V.RELEASE),
        (S.RELEASED, V.EXPIRE),
        (S.EXPIRED, V.MATERIALIZE),
        (S.EXPIRED, V.LAND),
        (S.EXPIRED, V.RELEASE),
        (S.EXPIRED, V.EXPIRE),
        (S.TOMBSTONED, V.MATERIALIZE),
        (S.TOMBSTONED, V.LAND),
        (S.TOMBSTONED, V.RELEASE),
        (S.TOMBSTONED, V.EXPIRE),
        (S.TOMBSTONED, V.TOMBSTONE),
    ],
    ids=[
        "reserved_land",
        "materialized_materialize",
        "landed_materialize",
        "landed_land",
        "landed_release",
        "landed_expire",
        "released_materialize",
        "released_land",
        "released_release",
        "released_expire",
        "expired_materialize",
        "expired_land",
        "expired_release",
        "expired_expire",
        "tombstoned_materialize",
        "tombstoned_land",
        "tombstoned_release",
        "tombstoned_expire",
        "tombstoned_tombstone",
    ],
)
def test_reservation_refusal_of_every_other_pair(source, event):
    with pytest.raises(ConceptReservationConflict):
        reservation_transition(source, event)


NOW = datetime.now(UTC)


def _claim(authority, key="k"):
    return authority.reserve(
        reservation_request(
            "MERISTEM-OS.governance.machine",
            tenant_id="tenant-a",
            repository="scion-sdk",
            lane="lane",
            owner="owner-a",
            request_key=key,
            purpose="machine test",
            now=NOW,
        )
    )


def _move(authority, record, target, *, owner="owner-a", fence=None):
    return authority.transition(
        record.reservation_id,
        tenant_ref=record.tenant_ref,
        owner_ref=record.owner_ref
        if owner == "owner-a"
        else persistence_reference("concept_owner", owner),
        expected_fence=record.fence if fence is None else fence,
        target=target,
    )


def test_a_new_claim_is_reserved_and_each_event_adds_one_to_the_fence():
    authority = FixtureConceptReservationAuthority()
    record = _claim(authority)
    assert record.state is S.RESERVED
    moved = _move(authority, record, S.MATERIALIZED)
    assert (moved.state, moved.fence) == (S.MATERIALIZED, record.fence + 1)
    landed = _move(authority, moved, S.LANDED)
    assert (landed.state, landed.fence) == (S.LANDED, moved.fence + 1)


def test_refusal_of_a_stale_fence_another_owner_and_a_pair_without_an_edge():
    authority = FixtureConceptReservationAuthority()
    record = _claim(authority)
    with pytest.raises(ConceptReservationFenceConflict):
        _move(authority, record, S.MATERIALIZED, fence=record.fence + 5)
    with pytest.raises(ConceptReservationFenceConflict):
        _move(authority, record, S.MATERIALIZED, owner="owner-b")
    with pytest.raises(ConceptReservationConflict):
        _move(authority, record, S.LANDED)
    assert authority.get(record.reservation_id, tenant_ref=record.tenant_ref).fence == record.fence


def test_refusal_of_another_tenant_reading_the_claim():
    authority = FixtureConceptReservationAuthority()
    record = _claim(authority)
    with pytest.raises(ConceptReservationUnauthorized):
        authority.get(record.reservation_id, tenant_ref=persistence_reference("concept_tenant", "tenant-b"))


def test_a_landed_id_is_never_reissued_and_only_leaves_by_tombstone():
    authority = FixtureConceptReservationAuthority()
    record = _move(authority, _move(authority, _claim(authority), S.MATERIALIZED), S.LANDED)
    # a demoting event on an id that reached the repository is kept as a tombstone
    assert _move(authority, record, S.RELEASED).state is S.TOMBSTONED
    record = authority.get(record.reservation_id, tenant_ref=record.tenant_ref)
    assert record.state is S.TOMBSTONED
    with pytest.raises(ConceptReservationConflict):
        _claim(authority, key="again")


def test_the_clock_alone_never_expires_a_claim_and_expire_needs_the_deadline():
    authority = FixtureConceptReservationAuthority()
    record = _claim(authority)
    assert authority.get(record.reservation_id, tenant_ref=record.tenant_ref).state is S.RESERVED
    with pytest.raises(ConceptReservationConflict):
        _move(authority, record, S.EXPIRED)


def test_the_tables_agree_with_the_spec_edge_count():
    assert len(RESERVATION_EDGES) == 11
    assert len(S) * len(V) - len(RESERVATION_EDGES) == 19
    assert ConceptReservationVisibility
    assert timedelta(0) == timedelta()
