# RM-WORKSPACE-HOST — Implementation tasks

Governing spec: [spec.md](spec.md). Design: [plan.md](plan.md). Rows: [requirements.md](requirements.md).

- [ ] T001 [US1] RM-WORKSPACE-HOST-R001.1 Write the workspace edge table, `transition` and the SQLite store
- [ ] T002 [US1] RM-WORKSPACE-HOST-R001.2 Add `CheckoutPort`, the open call, the idempotency table and the circuit breaker
- [ ] T003 [US1] RM-WORKSPACE-HOST-R001.4 Read the location setting and report it in the record
- [ ] T004 [US1] RM-WORKSPACE-HOST-R002.3 Write `confine` with the descriptor walk
- [ ] T005 [US1] RM-WORKSPACE-HOST-R002.1 Write `list_page`, `stat`, `read_range` and the secret path hints
- [ ] T006 [US1] RM-WORKSPACE-HOST-R002.4 Write the size checks, the binary sniff and the chunked range read
- [ ] T007 [US1] RM-WORKSPACE-HOST-R002.2 Write `write_atomic`, the per-file lock and the idempotency table
- [ ] T008 [US1] RM-WORKSPACE-HOST-R002.5 Write `create`, `delete` and `rename` with the idempotency check
- [ ] T009 [US1] RM-WORKSPACE-HOST-R003.1 Write the watch session, the coalescing window and the shared ignore matcher
- [ ] T010 [US1] RM-WORKSPACE-HOST-R003.2 Write the overflow handler and the rescan
- [ ] T011 [US2] RM-WORKSPACE-HOST-R005.1 Write the trust edge table, `apply_trust_event` and the trust store
- [ ] T012 [US2] RM-WORKSPACE-HOST-R005.3 Write the typed `AuditEvent`, the append-only log and the list tool
- [ ] T013 [US2] RM-WORKSPACE-HOST-R005.4 Write `require_tenant`, the identity check and the isolation test
- [ ] T014 [US2] RM-WORKSPACE-HOST-R005.5 Write `spawn`, `require_trusted` and the static scan test
- [ ] T015 [US1] RM-WORKSPACE-HOST-R001.3 Write `resolve`, the allowed tool list and the dependency list check
- [ ] T016 [US1] RM-WORKSPACE-HOST-R004.1 Write `run_search` and the typed argument builder
- [ ] T017 [US1] RM-WORKSPACE-HOST-R004.2 Add the match and time budget, the cancel hook and the concurrency cap
- [ ] T018 [US2] RM-WORKSPACE-HOST-R005.2 Write `resolve_env`, `ResolvedEnv` and the canary capture test
- [ ] T019 [US1] RM-WORKSPACE-HOST-R008.1 Write the tree builder and the three limit measurements
- [ ] T020 [US1] RM-WORKSPACE-HOST-R009.1 Declare the entry point, the tool list, the scopes and the actor requirement
- [ ] T021 [US1] RM-WORKSPACE-HOST-R009.2 Write `facts.py`, the `source_meta` declaration and the ontology pack
- [ ] T022 [US1] RM-WORKSPACE-HOST-R009.3 Write the served journey and the recorded manager port
- [ ] T023 [US1] RM-WORKSPACE-HOST-R001.5 Add the idle watcher, suspend and resume, and the per-workspace cache directories
- [ ] T024 [US3] RM-WORKSPACE-HOST-R006.1 Write `materialize` with the resume cursor and digest check
- [ ] T025 [US3] RM-WORKSPACE-HOST-R006.2 Write `submit_draft` and the engine-first save order
- [ ] T026 [US3] RM-WORKSPACE-HOST-R007.1 Write `CollabRoom` and the save path
- [ ] T027 [US3] RM-WORKSPACE-HOST-R007.2 Write `PresenceHub` with the rate limit and the expiry
- [ ] T028 [US3] RM-WORKSPACE-HOST-R005.6 Write `store_pack` and the digest-named pack store
- [ ] T029 [US2] RM-WORKSPACE-HOST-R010.1 Write the host `pyproject.toml`, the `release-packages` declaration and the import walker test
- [ ] T030 [US2] RM-WORKSPACE-HOST-R010.2 Write `child_environment`, `FORBIDDEN_ENV` (in `secrets.py`) and `validate_refs`
- [ ] T031 [US2] RM-WORKSPACE-HOST-R010.3 Write the manager side import test
- [ ] T033 [US2] RM-WORKSPACE-HOST-R005.7 Write the sandbox command, the check before each start and the canary test with a real child
- [ ] T034 [US2] RM-WORKSPACE-HOST-R005.8 Write the share table, the owner check of every call and the three share tools
- [ ] T032 [US2] RM-WORKSPACE-HOST-R009.4 Render the machine classes into the pack and type `WorkspaceFact.state`
- [ ] T035 [US1] RM-WORKSPACE-HOST-R001.6 Pass `APPROVAL_REQUIRED` on, read the reference from the request metadata and hand it to the one named manager call
