"""Prove the local state mirror cannot silently drift from RMDD-16's authority."""

from __future__ import annotations

import importlib

from repository_manager.concept_coordination.state import (
    ConceptClaimState,
    ConceptClaimVisibility,
)


def test_claim_state_values_match_the_authority_module() -> None:
    module = importlib.import_module(
        "repository_manager.governance.concept_reservation"
    )
    assert {member.value for member in ConceptClaimState} == {
        member.value for member in module.ConceptReservationState
    }
    assert {member.value for member in ConceptClaimVisibility} == {
        member.value for member in module.ConceptReservationVisibility
    }
