# Seam: lifecycle events delivered to the arbora fleet events door

Provider: arbora ARBORA-MONITORING-R001
Consumer: repository-manager RM-RELEASE-R033.5

The provider row is ARBORA-MONITORING-R001, which owns the receiver of fleet events. The consumer row is RM-RELEASE-R033.5, whose outbox delivers each lifecycle event at least once.

## Wire shape

The consumer posts one JSON object per event to the fleet events door with a bearer token. The object holds `source`, `kind`, `subject`, `transition_id`, `event_key`, `fingerprint` (equal to the event key), `starts_at` (the transition time), `playbook`, `domain`, `affected`, `cause_hint`, `severity` and `tenant`. It holds no root cause key; the platform derives it. The event key is the SHA-256 of source, kind, subject and transition id. The provider drops a repeated key and answers accepted for it.

## Refusal codes

`SIGNAL_EVENT_REFUSED` is the consumer name for a refused post. The provider answers 401 for a bad token and 422 for a malformed object; both leave the entry in the consumer outbox.

## Authoritative types

The event object and the key rule: `RM-RELEASE-R033.5`. The receiver and the case record: the arbora native-monitoring spec.

## Test vectors

`tests/test_signal_outbox.py::test_outbox_is_durable_bounded_and_delivers_at_least_once` (planned) and `tests/test_signal_outbox.py::test_event_carries_fingerprint_start_playbook_and_affected_and_no_root_cause_key` (planned).
