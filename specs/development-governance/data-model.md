# RM-GOVERNANCE — Data model

Governing spec: [spec.md](spec.md). Rows: [requirements.md](requirements.md).

## Entities

| Entity | Fields | Storage |
|---|---|---|
| `LaneRecord` | `lane_id`, `repository_id`, `branch`, `owner_id`, `fence`, `state` (lane machine), `version`, `heartbeat_at`, `expires_at`, `ttl_seconds`, `last_transition` | the lane registry table `lanes`, one row per lane |
| `ConceptReservationRecord` | `reservation_id`, `state` (concept-reservation machine), `visibility`, `fence`, `created_at`, `expires_at`, `transitioned_at` and the per-state timestamps | one native node per reservation, written by compare-and-set |
| `DocumentationFinding` | `finding_id`, `rule`, `path`, `subject`, `message`, `lifecycle` (finding machine) | the review contract record |

Ontology classes (module `harness`): `LaneLease` for the lane machine, `ConceptReservation` for the concept-reservation machine and `ReviewFinding` for the finding machine. Each class has one individual per state and one per event, generated from the tables below by the statechart generator of `MEDULLA-FORMAL-VERIFICATION-R001.8`; no one types them by hand. The per-state timestamps of a record are derived read-only views of the transition log and never decide a state.

## State machine: lane

One transition function, `lane_transition(state, event)` in `repository_manager/lane_record.py`, serves the in-memory registry, the durable registry and the native authority. A `Heartbeat` edge renews the lease and keeps the state. A repeat of the event that produced the current state returns the record and changes nothing.

| From | Event | To |
|---|---|---|
| Allocating | Activate | Active |
| Allocating | Heartbeat | Allocating |
| Allocating | Abort | Aborted |
| Allocating | Expire | Expired |
| Active | Heartbeat | Active |
| Active | Submit | Submitted |
| Active | Finish | Landed |
| Active | Abort | Aborted |
| Active | Expire | Expired |
| Active | Quarantine | Quarantined |
| Submitted | Heartbeat | Submitted |
| Submitted | Finish | Landed |
| Submitted | Reject | Rejected |
| Submitted | Abort | Aborted |
| Submitted | Expire | Expired |
| Submitted | Quarantine | Quarantined |
| Expired | Quarantine | Quarantined |
| ObservedLegacy | Adopt | Active |

Initial: Allocating (a discovery scan creates ObservedLegacy, and only `Adopt` leaves it).
Terminal: Landed, Aborted, Rejected, Quarantined.
Refusal: `WORKSPACE_STATE_ILLEGAL` for a pair that has no edge (the lane record stays unchanged), `WORKSPACE_FORBIDDEN` for an owner or fence mismatch.
Illegal pairs: Allocating+Submit, Allocating+Finish, Allocating+Reject, Allocating+Quarantine, Allocating+Adopt, Active+Activate, Active+Reject, Active+Adopt, Submitted+Activate, Submitted+Submit, Submitted+Adopt, Landed+Activate, Landed+Heartbeat, Landed+Submit, Landed+Finish, Landed+Reject, Landed+Abort, Landed+Expire, Landed+Quarantine, Landed+Adopt, Aborted+Activate, Aborted+Heartbeat, Aborted+Submit, Aborted+Finish, Aborted+Reject, Aborted+Abort, Aborted+Expire, Aborted+Quarantine, Aborted+Adopt, Rejected+Activate, Rejected+Heartbeat, Rejected+Submit, Rejected+Finish, Rejected+Reject, Rejected+Abort, Rejected+Expire, Rejected+Quarantine, Rejected+Adopt, Expired+Activate, Expired+Heartbeat, Expired+Submit, Expired+Finish, Expired+Reject, Expired+Abort, Expired+Expire, Expired+Adopt, Quarantined+Activate, Quarantined+Heartbeat, Quarantined+Submit, Quarantined+Finish, Quarantined+Reject, Quarantined+Abort, Quarantined+Expire, Quarantined+Quarantine, Quarantined+Adopt, ObservedLegacy+Activate, ObservedLegacy+Heartbeat, ObservedLegacy+Submit, ObservedLegacy+Finish, ObservedLegacy+Reject, ObservedLegacy+Abort, ObservedLegacy+Expire, ObservedLegacy+Quarantine.

## State machine: concept-reservation

One transition function, `reservation_transition(state, event)` in `repository_manager/governance/concept_reservation.py`, serves the native authority and the fixture authority. Each accepted event adds one to `fence`. `Expire` is an event applied by the sweep when `now` passes `expires_at`; the clock alone never changes a stored state.

| From | Event | To |
|---|---|---|
| Reserved | Materialize | Materialized |
| Reserved | Release | Released |
| Reserved | Expire | Expired |
| Reserved | Tombstone | Tombstoned |
| Materialized | Land | Landed |
| Materialized | Release | Released |
| Materialized | Expire | Expired |
| Materialized | Tombstone | Tombstoned |
| Landed | Tombstone | Tombstoned |
| Released | Tombstone | Tombstoned |
| Expired | Tombstone | Tombstoned |

Initial: Reserved.
Terminal: Tombstoned.
Refusal: `CONCEPT_RESERVATION_CONFLICT` for a pair that has no edge, `CONCEPT_RESERVATION_FENCE_CONFLICT` for a stale fence, `CONCEPT_RESERVATION_UNAUTHORIZED` for another owner.
Illegal pairs: Reserved+Land, Materialized+Materialize, Landed+Materialize, Landed+Land, Landed+Release, Landed+Expire, Released+Materialize, Released+Land, Released+Release, Released+Expire, Expired+Materialize, Expired+Land, Expired+Release, Expired+Expire, Tombstoned+Materialize, Tombstoned+Land, Tombstoned+Release, Tombstoned+Expire, Tombstoned+Tombstone.

## State machine: finding

One transition function, `finding_transition(state, event)` in `repository_manager/development/contracts/documentation.py`. `Vanish` is the event of a re-review that no longer reports the finding; `Reappear` is the event of a re-review that reports a Resolved finding again.

| From | Event | To |
|---|---|---|
| Open | Vanish | Resolved |
| Open | Accept | Accepted |
| Open | Supersede | Superseded |
| Resolved | Reappear | Open |
| Accepted | Supersede | Superseded |

Initial: Open.
Terminal: Superseded.
Refusal: `FINDING_STATE_ILLEGAL` for a pair that has no edge.
Illegal pairs: Open+Reappear, Resolved+Vanish, Resolved+Accept, Resolved+Supersede, Accepted+Reappear, Accepted+Vanish, Accepted+Accept, Superseded+Reappear, Superseded+Vanish, Superseded+Accept, Superseded+Supersede.

## State machine: git-write

One transition function, `git_write_transition(state, event)` in `repository_manager/git_write.py`. `Review` and `Approve` carry the changeset digest; `Revise` returns the write to Drafted and clears the approval.

| From | Event | To |
|---|---|---|
| Drafted | Review | Reviewed |
| Drafted | Refuse | Refused |
| Reviewed | Approve | Approved |
| Reviewed | Revise | Drafted |
| Reviewed | Refuse | Refused |
| Approved | Revise | Drafted |
| Approved | Write | Written |
| Approved | Refuse | Refused |
| Approved | Fail | Failed |

Initial: Drafted.
Terminal: Written, Refused, Failed.
Refusal: `GIT_WRITE_STATE_ILLEGAL` for a pair that has no edge, `GIT_WRITE_NOT_APPROVED` for a Write before Approved or an approver equal to the author when the proof names no principal, `GIT_WRITE_SELF_APPROVAL` when the verified proof names the author as approver, `GIT_WRITE_DIGEST_MISMATCH` when the digest to write differs from the approved digest, `WORKSPACE_STATE_ILLEGAL` and `WORKSPACE_FORBIDDEN` from the lease guard. A refusal leaves the record and the checkout unchanged.
Illegal pairs: every pair of the six states and the six events that is not in the table above.
