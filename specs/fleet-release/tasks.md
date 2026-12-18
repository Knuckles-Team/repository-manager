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
- [x] T026 [US4] RM-RELEASE-R026 One release order, computed from declared dependencies
- [x] T027 [US4] RM-RELEASE-R027 The manifest declares no phases; the computed order is the only ordering
- [x] T028 [US4] RM-RELEASE-R028 The release train is a closed state machine
- [x] T029 [US4] RM-RELEASE-R029 No package publishes before its requirements are published
- [x] T030 [US4] RM-RELEASE-R030 The train drives the candidate machine and a propagation is a train
- [x] T031 [US4] RM-RELEASE-R031 Wiring: the train is reached from the repository-manager CLI
- [x] T032 [US4] RM-RELEASE-R032 Hot-path proof: a train publishes a package only after its dependency
