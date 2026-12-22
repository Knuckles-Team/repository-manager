# RM-RELEASE — Tasks

One task per leaf row of `requirements.md`, producer first: census, graph and digest precede execution gating, routes and receipts; the rollout and the tag-only publication are independent. Each task names its row; the row holds the files, the caller chain and the proof.

## Tasks

- [ ] T001 [US1] RM-RELEASE-R001 Dependency-ordered fleet release planning
- [ ] T002 [US1] RM-RELEASE-R002 Complete per-repository dependency census
- [x] T003 [US1] RM-RELEASE-R003 Acyclic, typed dependency graph per release scope
- [x] T004 [US1] RM-RELEASE-R004 Immutable, content-addressed release plan digest
- [ ] T005 [US2] RM-RELEASE-R005 Dependency-ordered execution with trusted gating
- [ ] T006 [US2] RM-RELEASE-R006 One shared admission contract across release routes
- [ ] T007 [US2] RM-RELEASE-R007 Per-stage receipts with retry and rollback evidence
- [x] T008 [P] [US2] RM-RELEASE-R008 Publish this package only from version tags
- [x] T009 [P] [US3] RM-RELEASE-R009 Deterministic, resumable version propagation: local validation, then a direct push behind a flag
- [x] T010 [US3] RM-RELEASE-R010 The dependents come from the real workspace graph
- [x] T011 [US3] RM-RELEASE-R011 The cheapest sufficient action per dependent
- [x] T012 [US3] RM-RELEASE-R012 The preview prints the plan and writes nothing
- [x] T013 [US3] RM-RELEASE-R013 Ranges follow the compatibility contract, not the minor
- [x] T014 [US3] RM-RELEASE-R014 Every reference is counted and the drift report is empty when done
- [x] T015 [US3] RM-RELEASE-R015 A declared per-repository preparation step
- [x] T016 [US3] RM-RELEASE-R016 Each dependent is validated with its own tests, in parallel, in isolation
- [x] T017 [US3] RM-RELEASE-R017 A re-run resumes and never bumps or publishes twice
- [x] T018 [US3] RM-RELEASE-R018 A push of a version bump is a release, with one publisher per repository
- [x] T019 [US3] RM-RELEASE-R019 The published release, not only main, decides what is behind
- [x] T020 [US3] RM-RELEASE-R020 The packaged seed is the public projection of the canonical manifest, and drift says so
- [x] T021 [US3] RM-RELEASE-R021 Release and image are declared commands with receipts, and a released level starts the next
- [x] T022 [US3] RM-RELEASE-R022 Each step is an operation with a typed request and a typed receipt
- [x] T023 [US3] RM-RELEASE-R023 Cargo and npm dependents move the same way
- [x] T024 [US3] RM-RELEASE-R024 A bump that leaves the version or the lock behind fails the row
- [x] T025 [US3] RM-RELEASE-R025 A main version the index does not serve is released as it is, and a requirements file is never edited
- [ ] T026 [US3] RM-RELEASE-R026 A new repository has every setting the shared pipeline needs before its first pull request
- [ ] T030 [US3] RM-RELEASE-R034 A scripted change goes over the repositories in groups: prove the child rows.
- [ ] T027 [US3] RM-RELEASE-R034.1 Run a declared script change over repositories without a version change; bind `tests/test_rollout_campaign.py::test_a_campaign_commits_only_the_named_files_and_no_version` (planned).
- [ ] T028 [US3] RM-RELEASE-R034.2 Wait for the published and starting versions of a group; bind `tests/test_rollout_campaign.py::test_a_group_waits_for_published_and_starting_versions` (planned).
- [ ] T029 [US3] RM-RELEASE-R034.3 Stop a campaign at the first unaccepted difference; bind `tests/test_rollout_campaign.py::test_the_first_difference_stops_every_later_repository` (planned).
- [ ] T040 [US3] RM-RELEASE-R040 Releases are listed in one read-only ledger
- [ ] T041 [US1] RM-RELEASE-R033.1 Add the webhook receiver, `ci_samples` and the budgeted fallback; bind the tests.
- [ ] T042 [US1] RM-RELEASE-R033.2 Add `train_transition` and the call in `Rollout`; bind the test.
- [ ] T043 [US1] RM-RELEASE-R033.3 Add `smoke_result`; bind the test.
- [ ] T044 [US1] RM-RELEASE-R033.4 Add `credential_samples` and the manifest list; bind the test.
- [ ] T045 [US1] RM-RELEASE-R033.5 Add `lifecycle_signals.py`, the outbox and the timer unit; bind the tests.
- [ ] T046 [US2] RM-RELEASE-R047 Wait for the complete artifact set before publishing, and refuse a partial publish
- [ ] T047 [US1] RM-RELEASE-R043 Wait for the release.
  - Files: new: `repository_manager/release_train.py`, new: `tests/test_release_train.py`.
  - Outcome: The test must start before the release, serve it during the wait, and never serve it.
  - Refusal triggers: RELEASE_NOT_SERVED.
  - Accept: `pytest tests/test_release_train.py::test_a_level_waits_until_its_release_is_served -q`.
- [ ] T048 [US1] RM-RELEASE-R048 Write the train machine.
  - Files: new: `repository_manager/release_train.py`, new: `tests/test_release_train.py`.
  - Outcome: The test must try every pair, fail the second of three releases, go on, and give a cycle.
  - Refusal triggers: TRAIN_TRANSITION_REFUSED, TRAIN_CYCLE.
  - Accept: `pytest tests/test_release_train.py::test_every_pair_of_state_and_event_is_legal_or_refused -q`.
