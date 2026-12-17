# RM-WORKSPACE-PROCESSES — Requirements quality checklist

Fill this before landing. Check an item only when the spec text satisfies it; an unchecked item blocks landing. Copy the file to `specs/<family>/checklists/requirements.md`.

## Content quality

- [x] No implementation detail leaks into the user stories
- [x] Every story states a user, an outcome and a reason
- [x] Every mandatory section is complete

## Requirement completeness

- [x] No `[NEEDS CLARIFICATION: ...]` marker remains
- [x] Each row is testable and unambiguous
- [x] Each `SC-` criterion is measurable and technology-agnostic
- [x] Acceptance scenarios cover each story
- [x] Edge cases are listed
- [x] Scope is bounded and dependencies are named by row ID
- [x] Assumptions are listed

## Readiness

- [x] Every row has a task line and a bound test or a test-spec entry
- [x] Each story can be delivered and proven on its own

## System design (constitution Article XXXIV)

- [x] Each new or changed served path states its peak request rate and latency budget
- [x] Servers keep no state between requests; files go to object storage
- [x] Each served read declares its consistency choice, and a caller reads its own write
- [x] Every call has a timeout; retries cover retryable errors only, with backoff and jitter
- [x] Every write request carries an idempotency key; handlers are idempotent; repeated failures go to a dead-letter queue
- [x] Each door rate-limits per principal and answers the exhausted code with a retry time
- [x] A failing dependency is cut off by a circuit breaker, and low-priority work is shed first
- [x] Each cache deletes on write, expires with jitter, refills through a single flight and reports its hit rate
- [x] Split data is placed by a stated key with consistent hashing
