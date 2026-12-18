# RM-RELEASE — Dependency aware fleet release

Component: Fleet release
Part: conn.infra.repository-manager — repository-manager

**Owner:** repository-manager. See [requirements.md](requirements.md) for the definition of every requirement ID.

## Outcome

A maintainer can release a selected set of repositories in an order derived from declared and observed dependency edges. A contributor can reproduce the planner with fixtures in a fresh checkout, without access to any operator infrastructure. The release refuses incomplete evidence, cycles, stale inputs and partial publication before mutating a repository.

## Scope

Owner: `repository-manager`, the sole owner of census, ordering, Git execution and receipts. The code is `repository_manager/development/` (`fleet_census.py`, `fleet_manifest.py`, `fleet_source_universe.py`, `workspace_release.py`, `workspace_release_plan.py`, `fleet_release_gate.py`, `fleet_evidence_provider.py`), `repository_manager/dependency_readiness.py` and `repository_manager/rollout.py`. Package managers and forges remain external systems; adapters return evidence rather than becoming alternate planners. No feature requires a pre-existing local fleet, private registry or live service. Unknown identity, private path, unverified version, missing mirror, unsupported syntax, uncertain publication and timeout fail closed with a diagnostic.

Why a spec: no other spec owns release planning and the dependency-floor rollout. Search: `git grep -n "release" -- specs` finds only this spec.

## User Scenarios & Testing

### User Story 1 - Plan a dependency-ordered release (Priority: P1)

The user is a release operator. The outcome is a frozen plan with deterministic stages, a digest and a reason for each edge.

**Acceptance scenarios**

1. **Given** a portable manifest and complete source observations, **When** the operator plans a release, **Then** the plan has deterministic stages and one digest that does not change when the input order changes.
2. **Given** an omitted repository or source, **When** the operator plans a release, **Then** the receipt is incomplete and no executable plan exists.
3. **Given** a two-node cycle or an upward phase edge, **When** the operator plans a release, **Then** a typed diagnostic names the members and no graph is returned.

Independent test: the bound tests of `RM-RELEASE-R001` to `RM-RELEASE-R004`.

### User Story 2 - Execute and recover safely (Priority: P1)

The user is a recovery operator. The outcome is that no stage mutates anything without trusted evidence, and a failed run shows what completed.

**Acceptance scenarios**

1. **Given** a missing artifact, a failed check or a stale predecessor, **When** a dependent stage starts, **Then** it is blocked before any mutation.
2. **Given** a dependency version with only an sdist, **When** readiness is checked, **Then** it fails unless the consumer allow-lists the package.
3. **Given** an injected push failure, **When** the run stops, **Then** a reconcilable partial record exists and success is never reported.

Independent test: the bound tests of `RM-RELEASE-R005` to `RM-RELEASE-R007`.

### User Story 3 - Move a package version through everything that depends on it (Priority: P2)

The user is a maintainer, or an arbora job acting for one. The outcome is that one command moves a new version of one package through its dependents, transitively and by level, at the lowest cost per repository, validated locally before anything is pushed.

**Acceptance scenarios**

1. **Given** a package and a version, **When** the maintainer runs `rollout preview`, **Then** each dependent shows its action, the references that change, its level and how a push of it reaches the index, and nothing is written.
2. **Given** a range that already admits the version, **When** `apply` runs, **Then** the dependent is relocked only, with no new package version.
3. **Given** a dependent that fails its own tests, **When** `apply` validates the fleet, **Then** that row fails with its cause and every other row proceeds.
4. **Given** an interrupted run, **When** it is re-run, **Then** it resumes from the ledger and never bumps or publishes twice.
5. **Given** a completed propagation, **When** `rollout drift` runs, **Then** it lists no reference behind the released version.

Independent test: the bound tests of `RM-RELEASE-R009` to `RM-RELEASE-R019`.

### User Story 4 - Release the fleet as one train (Priority: P1)

The user is a release operator. The outcome is one release order computed from what each package declares, and a train that never lets a package publish before the packages it requires.

**Acceptance scenarios**

1. **Given** a package that requires a newer version of another workspace package than the index serves, **When** it is made to start publishing first, **Then** the train refuses with `RELEASE_DEPENDENCY_UNMET` naming the requirement.
2. **Given** manifest phases that put a package before one it requires, or that release both in one bulk phase, **When** the order is checked, **Then** the check refuses and names the requirement and both phases.
3. **Given** a publication that stopped, **When** the operator runs it again, **Then** the package is INTERRUPTED, then PUBLISHING again with the same signed-off bytes.
4. **Given** a version propagation, **When** it waits for a dependency, **Then** the edge it waits on is the train's.

Independent test: the bound tests of `RM-RELEASE-R026` to `RM-RELEASE-R032`.

## Requirements

- **FR-019**: The release order is computed from declared dependencies, and the phases must agree with it (`RM-RELEASE-R026`, `RM-RELEASE-R027`).
- **FR-020**: The release train is a closed, persisted state machine declared in the ontology pack (`RM-RELEASE-R028`).
- **FR-021**: No package publishes before its requirements are published or on the index (`RM-RELEASE-R029`).
- **FR-022**: The train drives the candidate machine, and a propagation takes its order from the train (`RM-RELEASE-R030`, `RM-RELEASE-R031`, `RM-RELEASE-R032`).
- **FR-001**: Planning derives order from declared and observed edges and rejects cycles (`RM-RELEASE-R001`, `RM-RELEASE-R003`).
- **FR-002**: The census is complete or explicit about what is missing (`RM-RELEASE-R002`).
- **FR-003**: The plan digest is content-addressed and order-independent (`RM-RELEASE-R004`).
- **FR-004**: Stages execute in order with trusted gating and receipts (`RM-RELEASE-R005`, `RM-RELEASE-R007`).
- **FR-005**: All routes share one admission contract (`RM-RELEASE-R006`).
- **FR-006**: Package publication happens only from version tags (`RM-RELEASE-R008`).
- **FR-007**: A version propagation is deterministic, locally validated and resumable (`RM-RELEASE-R009`, `RM-RELEASE-R017`).
- **FR-008**: The dependents, their levels and the cheapest action per dependent come from the real workspace graph (`RM-RELEASE-R010`, `RM-RELEASE-R011`, `RM-RELEASE-R019`).
- **FR-009**: The preview writes nothing and states which pushes release (`RM-RELEASE-R012`, `RM-RELEASE-R018`).
- **FR-010**: Ranges follow the compatibility contract (`RM-RELEASE-R013`).
- **FR-011**: Every reference is counted and the drift report is empty when done (`RM-RELEASE-R014`).
- **FR-012**: Preparation, validation and publication are declared commands (`RM-RELEASE-R015`, `RM-RELEASE-R016`, `RM-RELEASE-R018`).
- **FR-013**: The packaged seed is the public projection of the canonical manifest and drift names a seed that fell behind or carries a private entry (`RM-RELEASE-R020`).
- **FR-014**: Release and image are declared steps with receipts bound to commit and digest, and a released level starts the next (`RM-RELEASE-R021`).
- **FR-015**: Each step is an operation with a typed request and receipt (`RM-RELEASE-R022`).
- **FR-016**: Cargo and npm dependents move like Python ones (`RM-RELEASE-R023`).
- **FR-017**: A bump that leaves the version or the lock behind fails the row (`RM-RELEASE-R024`).
- **FR-018**: A main version the index does not serve is released as it is; a requirements file is never edited (`RM-RELEASE-R025`).

## Success Criteria

- **SC-001**: Permuted equivalent input yields one plan digest (`RM-RELEASE-R004`).
- **SC-002**: A blocked predecessor leaves every dependent repository unmodified (`RM-RELEASE-R005`).
- **SC-003**: Re-running a propagation bumps and publishes nothing twice (`RM-RELEASE-R017`).
- **SC-004**: One failing dependent never blocks an unrelated one (`RM-RELEASE-R016`).
- **SC-005**: After a completed propagation the drift report is empty (`RM-RELEASE-R014`).

- **SC-006**: A package requiring an unpublished version of a workspace package cannot start publishing (`RM-RELEASE-R029`, `RM-RELEASE-R032`).

## Edge Cases

- A same-basename package in two repositories: identity is explicit and an ambiguous owner refuses.
- A cargo plain version: read as a caret floor; a node tag or compound range fails closed.
- A lock that resolves below the version: the row fails and a re-run retries it.
- A repository added to the workspace manifest is included with no configuration; an archived repository is excluded.
- A dependency whose published release is behind its main is released before its dependents.
- The forge is unreachable during readiness: the check degrades to the wheel rule.

## Assumptions

- The manifest is a portable input; on-disk Git repositories and hosted artifacts are execution evidence.
- Fleet activation stays closed until canonical metadata and live consumers can cut over together.
- Offline fixtures cover all logic; a live rehearsal on a contributor's own repositories is optional.
