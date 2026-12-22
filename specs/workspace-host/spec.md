# RM-WORKSPACE-HOST — Workspace host

Owner: repository-manager. Cross-repo IDs: `ARBORA-OPS-R946`, `ARBORA-OPS-R850`, `RM-GOVERNANCE-R040.1`, `MEDULLA-SDLC-R040`, `MEDULLA-SCM-R020.1`, `SCION-CONNECTOR-CONTROL-R035`, `SCION-SOURCE-INGEST-R017`.

## Delivery mapping

Component: Workspace host
Part: conn.infra.repository-manager.workspacehost — Workspace host
Depends-on: [Hosted API operations](https://github.com/Knuckles-Team/arbora/blob/main/specs/hosted-api-operations/requirements.md), [Connector control](https://github.com/Knuckles-Team/scion-sdk/blob/main/specs/scion-connector-control/requirements.md), [Source ingest](https://github.com/Knuckles-Team/scion-sdk/blob/main/specs/scion-source-ingest/requirements.md), [Development governance](https://github.com/Knuckles-Team/repository-manager/blob/main/specs/development-governance/requirements.md), [Development lifecycle](https://github.com/Knuckles-Team/medulla/blob/main/specs/development-lifecycle/requirements.md), [Source changesets](https://github.com/Knuckles-Team/medulla/blob/main/specs/source-changesets/requirements.md)
References: [Processes specification](../workspace-processes/spec.md)
Code: ../../packages/workspace-host/glebe_connector/lifecycle.py ../../packages/workspace-host/glebe_connector/files.py ../../packages/workspace-host/glebe_connector/trust.py

## Purpose

The workspace host runs where a project's code is. It owns the workspace record and its lifecycle, the environment, the files, the directory watch, text search, workspace trust, secret references, audit events and tenant isolation. It owns the collaboration channels and the graph-rooted workspace. It serves them to the door through the connector SDK and opens no listener of its own. The sibling processes specification owns terminals, language servers, debug adapters, tasks and ports.

## Why a new spec

The search `git grep -n "workspace" -- specs` in this repository found no row before this family. In the other owners, `git grep -n "workspace.files\|workspace host" -- specs` in the arbora, scion-sdk, repository-manager and medulla checkouts found no row that serves files or trust for an editor. The door holds no runtime (`ARBORA-OPS-R946` routes to a host), the in-run harness holds no server, and the repository manager keeps worktrees and gates only. No spec owns the behaviour, so this family owns it.

## Scope and interfaces

In scope: the `Workspace` record and its machines, the checkout lease call, environment resolution, file tools, the `watch`, `collab` and `presence` channels, the search tool, trust, secret references, audit events, tenant isolation, the facts report, the declared tools and the quality limits. Out of scope: admission, scopes and the channel endpoint (arbora), channel framing (scion-sdk), worktrees and commits (repository-manager), facts and changesets (medulla), the editor (arbora-ide), and every process family (the processes specification).

## User Scenarios & Testing

### User Story 1 - A developer opens a project and edits it (Priority: P1)

A developer opens a repository branch as a workspace at a location, browses and edits files, searches the text and watches changes, so that the editor works on the real checkout without a local clone.

**Acceptance Scenarios**:

1. **Given** a repository and a branch, **When** the developer opens a workspace, **Then** the host leases one checkout, reaches Ready and reports its location.
2. **Given** a Ready workspace, **When** the developer saves a file with a stale revision, **Then** the host refuses with `FILE_CONFLICT` and returns the current revision.
3. **Given** a Trusted workspace, **When** the developer searches for a pattern, **Then** the host streams at most 10000 matches within 5 s.
4. **Given** open directories, **When** files change in a burst, **Then** the host sends one event per path within a 50 ms window.

### User Story 2 - An owner keeps the host safe (Priority: P1)

An owner grants or revokes trust, keeps secrets out of every output and keeps tenants apart, so that opening a project never runs its code or leaks a credential by accident.

**Acceptance Scenarios**:

1. **Given** an Untrusted workspace, **When** any caller starts a process, **Then** the host refuses with `WORKSPACE_TRUST_REQUIRED` before any side effect.
2. **Given** a workspace with secret references, **When** the host starts a process, **Then** the child sees the values of declared sources and no response, log or audit event holds one.
3. **Given** two tenants, **When** one asks for the other's workspace, **Then** the host answers `WORKSPACE_NOT_FOUND`.
4. **Given** a host process environment that holds a forge or release credential, **When** the host starts a process, **Then** the child environment holds no such name, and the host package imports nothing from the repository manager.

### User Story 3 - A team edits in the graph and together (Priority: P2)

A team opens a workspace from the graph and edits one file together, so that the graph stays the source of truth and people and agents see each other.

**Acceptance Scenarios**:

1. **Given** a branch revision, **When** a person opens a graph workspace, **Then** the host materializes that revision and lists any denied subpath.
2. **Given** a graph workspace, **When** a person saves, **Then** the host writes the cache file only after the engine accepts the draft changeset.
3. **Given** two people in one file, **When** both type, **Then** the host merges the updates and saves with the revision check, and an agent principal is refused as editor.

### Edge Cases

- A path with `..`, an absolute path or an outward symlink refuses with `PATH_ESCAPE`.
- A write over 10 MiB or a read over 100 MiB refuses with `FILE_TOO_LARGE`.
- A directory event queue over 10000 events emits `WATCH_OVERFLOW` and a rescan.
- A broken dev container file refuses with `ENVIRONMENT_UNRESOLVED` and never falls back to a manifest.
- A host that restarts with no trust record reads every workspace as Untrusted.
- An unreachable repository manager fails the open with `WORKSPACE_LOCATION_UNREACHABLE`.

## Requirements

- **FR-001**: The host runs one explicit workspace machine, leases the checkout and resolves the environment from the dev container file or toolchain manifests. Rows: `RM-WORKSPACE-HOST-R001`.
- **FR-002**: The host serves listing, ranged reads, atomic writes and mutations confined to the root. Rows: `RM-WORKSPACE-HOST-R002`.
- **FR-003**: The host coalesces directory events and rescans after an overflow. Rows: `RM-WORKSPACE-HOST-R003`.
- **FR-004**: The host streams text search under match and time limits. Rows: `RM-WORKSPACE-HOST-R004`.
- **FR-005**: The host enforces trust, declared secret sources, process isolation, the owner check, audit events and tenant isolation. Rows: `RM-WORKSPACE-HOST-R005`.
- **FR-006**: The host opens a workspace from the graph and submits saves as draft changesets. Rows: `RM-WORKSPACE-HOST-R006`.
- **FR-007**: The host serves the collab and presence channels. Rows: `RM-WORKSPACE-HOST-R007`.
- **FR-008**: A gate measures listing, search and read numbers. Rows: `RM-WORKSPACE-HOST-R008`.
- **FR-009**: The connector declares its tools, scopes, facts and a served proof. Rows: `RM-WORKSPACE-HOST-R009`.
- **FR-010**: The host is a separate distribution that never imports the manager, gives no child a forge or release credential and is reached by the manager only through the channel and tool contract. Rows: `RM-WORKSPACE-HOST-R010`.

## Success Criteria

- **SC-001**: The first page of a 100000-entry directory returns in 300 ms p95, the first search result over 500000 files in 500 ms p95 and a 1 MiB read in 50 ms p95. Rows: `RM-WORKSPACE-HOST-R008`.
- **SC-002**: No process starts in an Untrusted workspace, a child reaches no credential, socket or process of the host, and a canary secret appears in no output. Rows: `RM-WORKSPACE-HOST-R005`.
- **SC-003**: A suspended workspace resumes in 10 s p95 with its caches. Rows: `RM-WORKSPACE-HOST-R001`.
- **SC-004**: The served journey passes with every refusal observed. Rows: `RM-WORKSPACE-HOST-R009`.
- **SC-005**: Two racing writers with one base revision produce one winner and one `FILE_CONFLICT`. Rows: `RM-WORKSPACE-HOST-R002`.
- **SC-006**: No import crosses between the host and the manager, and no forge or release credential name reaches a child process. Rows: `RM-WORKSPACE-HOST-R010`.

## Assumptions

- The repository manager serves `rm_workspace_checkout` as `RM-GOVERNANCE-R040.1` states.
- The SDK serves channels, sequence numbers and replay for the declared kinds (the processes specification declares them).
- The reference host class for the limits gate is a laptop-class machine with a local solid-state disk.
- One host serves one tenant at one location.
