# RM-WORKSPACE-PROCESSES — Workspace processes

Owner: repository-manager. Cross-repo IDs: SCION-CONNECTOR-CONTROL-R945.1, SCION-CONNECTOR-CONTROL-R945.2, IDE-EDITOR-R002.1, IDE-EDITOR-R002.2, ARBORA-OPS-R996.8.

## Delivery mapping

Component: Workspace processes
Part: conn.infra.repository-manager.workspaceprocesses — Workspace processes
Depends-on: [Connector channels](https://github.com/Knuckles-Team/scion-sdk/blob/main/specs/scion-connector-control/spec.md)

## Purpose

The workspace host runs the processes of a workspace: shells, language servers, debug adapters, tasks and tests, and forwarded ports. It starts each process through one launcher and the host `spawn`, after a trust check. It relays language server, debug adapter and terminal bytes and never reads them. It turns test and analysis result files into check run records. It declares its channel kinds to the SDK and opens no listener of its own.

## Why a new spec

The sibling family `RM-WORKSPACE-HOST` owns the workspace lifecycle, files, watch, search, trust, secrets, audit and tenancy. No row owns a process. The search `git grep -n -i -e terminal -e "language server" -e "debug adapter" -e task -e port -- specs` over this repository found no row outside this family. The searches by prefix in the arbora, scion-sdk, repository-manager, axil and overstory specs found no row that starts, relays or supervises a workspace process; the console terminal row of the desktop client hosts a terminal interface and starts no workspace shell. This family adds the process capabilities and nothing the host family or another owner holds.

## Scope and interfaces

In scope: terminals, language server and debug adapter relay, tasks, test and analysis result ingestion, port detection and forwarding, the channel declaration, the launcher and the performance limits of these paths. Out of scope: admission, scopes and the channel endpoint (Arbora), channel framing (the SDK), worktrees and commits (repository-manager), the editor (the editor package), and the facts and impact selection of the engine.

## User Scenarios & Testing

### User Story 1 - A person works in a shell in the workspace (Priority: P1)

A person opens a terminal in a trusted workspace, types commands, closes the browser tab and returns later, so that long jobs and shell history survive a lost connection.

**Acceptance Scenarios**:

1. **Given** a trusted workspace, **When** the person opens a terminal and types a command, **Then** the output arrives unchanged and in order.
2. **Given** a running terminal, **When** the client disconnects and reattaches within 30 min, **Then** the person receives the last 1 MiB of output and live output continues.
3. **Given** eight open terminals, **When** the person opens a ninth, **Then** the connector refuses with `TERMINAL_LIMIT`.

### User Story 2 - A person gets language intelligence (Priority: P1)

A person opens a source file and the editor talks to the language server of the project, so that completion, diagnostics and definitions work without any setup.

**Acceptance Scenarios**:

1. **Given** a catalog entry for the language, **When** the editor opens the `lsp` channel, **Then** the connector starts the server once and relays bytes unchanged.
2. **Given** a running server, **When** it crashes, **Then** the connector restarts it after 1 s and the editor receives a state frame.
3. **Given** a project file that names a command outside the catalog, **When** the editor opens the channel, **Then** the connector refuses with `TOOL_NOT_ADMITTED`.

### User Story 3 - A person runs tests and reads the results (Priority: P2)

A person runs a project task or test suite and sees live output and a result list, so that failures lead to the right file and line.

**Acceptance Scenarios**:

1. **Given** a project with a test manifest, **When** the person lists tasks, **Then** the connector returns the discovered tasks without starting a process.
2. **Given** a test task that writes JUnit XML, **When** it finishes, **Then** a check run holds the counts and the failed cases.
3. **Given** a task named at a build host, **When** the checkout there is at another revision, **Then** the connector refuses with `REVISION_NOT_ON_CHAIN`.

### User Story 4 - A person previews a running server (Priority: P2)

A person starts a development server in the workspace and forwards its port, so that only that person can open the preview.

**Acceptance Scenarios**:

1. **Given** a server in a terminal, **When** the person lists ports, **Then** the port appears.
2. **Given** a forwarded port, **When** another principal lists ports, **Then** that port shows as not forwarded.

### User Story 5 - A person debugs a program (Priority: P3)

A person launches a program under a debug adapter or attaches to a running workspace process, so that breakpoints and stepping work.

**Acceptance Scenarios**:

1. **Given** a catalog entry for the adapter, **When** the editor opens the `dap` channel, **Then** the connector starts the adapter and relays bytes unchanged.
2. **Given** a process outside the workspace tree, **When** the editor asks to attach, **Then** the connector refuses with `WORKSPACE_FORBIDDEN`.

### User Story 6 - The connector stays inside its boundary and its limits (Priority: P1)

The operator needs every process to start only in a trusted workspace, no extra network listener, and fast echo, so that the connector is safe to expose through Arbora.

**Acceptance Scenarios**:

1. **Given** an untrusted workspace, **When** any process start is requested, **Then** the connector refuses with `WORKSPACE_TRUST_REQUIRED` and starts nothing.
2. **Given** a running connector, **When** its sockets are listed, **Then** only the SDK transport listens.
3. **Given** the latency gate, **When** terminal echo is measured on loopback, **Then** p95 is at most 30 ms.

### Edge Cases

- A terminal process that ignores the hang-up is killed after 5 s.
- A scrollback request for a terminal that ended more than 300 s ago is refused with `CHANNEL_RESUME_EXPIRED`.
- A result file above 32 MiB is refused with `FILE_TOO_LARGE`, and the task state stays as it ended.
- A result file with a DTD or entities is refused with `CHECK_RESULT_INVALID`.
- A language server that crashes 11 times in 10 min stops restarting and stays Failed until the client reopens the channel.
- A secret reference that cannot be resolved stops the start with `SECRET_REFERENCE_UNRESOLVED` and no process runs.
- A request for a workspace of another tenant answers `WORKSPACE_NOT_FOUND`, the same as an absent workspace.

## Requirements

- **FR-001**: The connector gives a person shells with reattach, bounded scrollback, limits and secret-safe environments. Rows: `RM-WORKSPACE-PROCESSES-R001`.
- **FR-002**: The connector starts language servers from the tool catalog and relays their bytes unchanged. Rows: `RM-WORKSPACE-PROCESSES-R002`.
- **FR-003**: The connector starts debug adapters and relays their bytes unchanged. Rows: `RM-WORKSPACE-PROCESSES-R003`.
- **FR-004**: The connector runs tasks and turns result files into check runs. Rows: `RM-WORKSPACE-PROCESSES-R004`.
- **FR-005**: The connector detects and forwards ports privately. Rows: `RM-WORKSPACE-PROCESSES-R005`.
- **FR-006**: The connector declares channels, starts processes through one launcher and takes identity from Arbora only. Rows: `RM-WORKSPACE-PROCESSES-R006`.
- **FR-007**: The connector meets measured latency and memory limits. Rows: `RM-WORKSPACE-PROCESSES-R007`.

## Success Criteria

- **SC-001**: Terminal input echo is at most 30 ms at p95 on loopback and 100 ms at p95 through the tunnel profile. Rows: `RM-WORKSPACE-PROCESSES-R007.1`.
- **SC-002**: A byte stream of any value passes the relay unchanged. Rows: `RM-WORKSPACE-PROCESSES-R002.2`.
- **SC-003**: No process starts in an untrusted workspace. Rows: `RM-WORKSPACE-PROCESSES-R006.3`.
- **SC-004**: The connector holds no listener beyond the SDK transport. Rows: `RM-WORKSPACE-PROCESSES-R006.2`.
- **SC-005**: A finished test task yields one check run with exact counts. Rows: `RM-WORKSPACE-PROCESSES-R004.3`.
- **SC-006**: A terminal transcript reaches no log, trace, audit event or file. Rows: `RM-WORKSPACE-PROCESSES-R001.6`.

## Assumptions

- Arbora admits each channel and checks scope and elevation before the connector sees a request.
- The SDK channel runtime of `SCION-CONNECTOR-CONTROL-R945.2` supplies sequence numbers, the replay ring, the bounded queue and the heartbeat.
- The workspace host family supplies the workspace record with its state, revision and resolved environment, the trust check, the secret resolver and the audit sink.
- Version control moves a checkout to a revision. The connector never runs git.
