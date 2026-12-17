# RM-WORKSPACE-PROCESSES — Implementation plan

Governing spec: [spec.md](spec.md). Rows: [requirements.md](requirements.md).

## Summary

The connector starts every workspace process through one launcher, after a trust check, and relays terminal, language server and debug adapter bytes without reading them. Tasks write JUnit XML and static analysis interchange files, and the connector turns those files into check run records. The connector declares its channel kinds to the SDK and opens no listener of its own. Measured gates hold terminal echo to 30 ms p95 on loopback and the relay overhead to 5 ms p95.

## Technical Context

- **Language/Version**: Python 3.14 (floor 3.12)
- **Primary Dependencies**: scion-sdk (connector contract and channel runtime), `psutil` (listening sockets and process trees), `defusedxml` (hardened XML parser for JUnit XML); the standard library for `termios`, `sqlite3` and JSON; the host family `spawn` for every start
- **Storage**: memory for terminals, scrollback, relay state and forwards; one `sqlite3` file of check runs in the connector state directory; no secret value and no output bytes on disk
- **Testing**: pytest with real child processes and a fixture project; the shared `packages/workspace-host/pytest.ini` of the host family sets `python_functions = *`, because some bound tests have no `test_` prefix, and test modules import modules, never bare functions; `packages/workspace-host/tests/perf` holds the latency and footprint gates
- **Target Platform**: Linux hosts and containers at the locations `local`, `remote`, `container` and `cloud`
- **Project Type**: connector (SDK entry point `scion_sdk.connector`)
- **Performance Goals**: terminal echo p95 at most 30 ms on loopback and 100 ms through the tunnel profile; relay overhead p95 at most 5 ms; first terminal output p95 at most 300 ms; connector resident memory at most 128 MiB
- **Constraints**: no listener of its own; no read of relayed bytes; every start checks trust first; transcripts and task output are secret-bearing; no git call
- **Scale/Scope**: 8 terminals, 4 debug sessions, one server per language, 4 running and 16 queued tasks and 32 forwards per workspace; 38 rows in 7 rollups

## Constitution Check

- WH-I One connector, no second door: pass. `RM-WORKSPACE-PROCESSES-R006.2` tests the listener set and the imports.
- WH-II Relay, never interpret: pass. `RM-WORKSPACE-PROCESSES-R002.2` binds `packages/workspace-host/tests/test_relay.py::relay_is_byte_transparent`.
- WH-III Trust before processes: pass. `RM-WORKSPACE-PROCESSES-R006.3` makes the launcher the only caller of `spawn`, which calls `require_trusted` first.
- WH-IV A secret is a reference: pass. `RM-WORKSPACE-PROCESSES-R001.5` and `RM-WORKSPACE-PROCESSES-R001.6` keep values in the child environment and terminal bytes in memory.
- WH-V Every lifecycle is an explicit machine: pass. `terminal`, `task` and `relay-process` are tables with one transition function and an edge test.
- WH-VI Tenants never share a process or a mount: pass. `RM-WORKSPACE-PROCESSES-R006.4` reads tenant and principal from the SDK context and `RM-WORKSPACE-HOST-R005.4` owns the isolation.
- WH-VII Reuse the reference tools: pass. Environments, search and file events stay in the host family. This family reuses `psutil`, the standard library PTY and `sqlite3`, and the SDK channel runtime.

## Project Structure

```text
packages/workspace-host/glebe_connector/processes/launcher.py      the one start path
packages/workspace-host/glebe_connector/processes/machines.py      terminal, task and relay-process tables
packages/workspace-host/glebe_connector/processes/terminal.py      TerminalManager
packages/workspace-host/glebe_connector/processes/scrollback.py    memory ring
packages/workspace-host/glebe_connector/processes/relay.py         ByteRelay
packages/workspace-host/glebe_connector/processes/language.py      LanguageServers
packages/workspace-host/glebe_connector/processes/debug.py         DebugAdapters
packages/workspace-host/glebe_connector/processes/catalog.py       ToolCatalog
packages/workspace-host/glebe_connector/processes/catalog/tools.toml  catalog data
packages/workspace-host/glebe_connector/processes/taskdefs.py      TaskDiscovery
packages/workspace-host/glebe_connector/processes/tasks.py         TaskRunner
packages/workspace-host/glebe_connector/processes/results.py       JUnit and SARIF ingest
packages/workspace-host/glebe_connector/processes/checks.py        CheckStore
packages/workspace-host/glebe_connector/processes/ports.py         Ports, ForwardTable
packages/workspace-host/glebe_connector/processes/channels.py      ChannelSpec table, register_all
packages/workspace-host/glebe_connector/processes/identity.py      request_identity
tests/                                         one test file per row group
packages/workspace-host/tests/perf/                                    latency and footprint gates
```

All of these paths are planned; the repository holds no code yet.

## Phase 0: Research

The unknowns and their resolutions are in [research.md](research.md).

## Phase 1: Design

- **Owner.** The workspace host owns process starts, relay, tasks, results and ports. Arbora owns admission and the channel endpoint. The SDK owns channel framing. The host family owns trust, secrets, audit and tenancy. Version control and worktrees stay with repository-manager. The engine owns impact selection.
- **Cohesion.** Everything that builds a start lives in `launcher.py`, and the one fork lives in `spawn.py` of the host family. Everything that changes a process state lives in `machines.py`. The three relays share `relay.py`. Result parsing changes with test report formats and lives in `results.py`, apart from the task runner.
- **Dependency direction.** The processes code calls the host family through `spawn`, the audit sink, the confined reader and `WorkspaceStore.get` (`contracts/host-services.md`). It calls the SDK and never the reverse. The host family never imports this code, so no cycle exists.
- **Interface depth.** `Launcher.start(StartSpec)` hides catalog resolution, `spawn` (trust, environment, secrets, identity), limits and audit behind one call. Its call sites are `packages/workspace-host/glebe_connector/processes/terminal.py`, `language.py`, `debug.py` and `tasks.py`. `ByteRelay` has two call sites: `language.py` and `debug.py`. `ToolCatalog.resolve` has the same two plus `terminal.py` and `taskdefs.py`.
- **Special cases.** One launcher serves four kinds, so no kind has its own start code. One machine function serves three machines. The relay treats a language server and a debug adapter alike. A debug adapter holds a restart budget of 0, so it needs no branch.
- **State.** `terminal`, `task` and `relay-process` are explicit machines with named states, events and one `transition` function. Their tables are in `data-model.md`. Forwards and the scrollback are records, not lifecycles.
- **Environment.** Every limit is a knob with a starting value: `WORKSPACE_MAX_TERMINALS` (8), `WORKSPACE_TERMINAL_DETACH_TTL_S` (1800), `WORKSPACE_TERMINAL_RETAIN_S` (300), `WORKSPACE_TASK_TIMEOUT_S` (3600), `WORKSPACE_TASKS_RUNNING` (4), `WORKSPACE_TASKS_QUEUED` (16). The tool catalog is data. A deployment varies them as configuration and no script holds logic.

### Lean boundary and the tool catalog

A language server command is data from the tool catalog. It is never a literal toolchain call in code. The Lean toolchain boundary of the ecosystem standard says that only a connector repository spawns the Lean toolchain. This repository is a connector, and it still holds no literal `lean`, `lake` or any other toolchain command in a Python module. The file `packages/workspace-host/glebe_connector/processes/catalog/tools.toml` holds each language entry, including a Lean entry, as argv data. The launcher starts argv that the catalog returns. The published gate `lean-boundary` therefore finds no spawn in code. A source scan test in `RM-WORKSPACE-PROCESSES-R002.1` fails when any module holds a literal toolchain command. A project file selects only an entry id, so a repository the user opens cannot name a command to run.

### Relay, never interpret

`ByteRelay` copies chunks of at most 65536 bytes and imports no protocol and no JSON module. A terminal, a language server and a debug adapter all use it or the PTY reader. The connector adds only its own frames: the terminal tags, the state frame and the task tags in `data-model.md`. The state frame is the connector's own report of a process. It holds no protocol content. The client negotiates capabilities with the server through the bytes that the relay passes.

### Secret-bearing data

Terminal bytes, language server bytes, debug adapter bytes and task output are secret-bearing, because a user can print any secret and files cross the channels. The handshake marks these four kinds secret-bearing. Nothing logs, traces or audits their bytes. The scrollback lives in memory only. Environment values travel only in the child environment. Audit events hold the kind, the workspace id, the principal and the exit status. The `message` fields of a check run are marked `x-secret-bearing` and the SDK redaction applies by default. A test and a result file never hold a secret value: a fixture builds a credential-shaped string at run time.

### System design

- **Request rate and latency.** A workspace sees one to ten interactive channel frames per second per terminal and one task call per minute. Echo p95 is 30 ms on loopback (`RM-WORKSPACE-PROCESSES-R007.1`). A list call answers in 50 ms p95 from memory or the check store.
- **State.** The connector keeps session state that the process owns: terminals, relay processes and forwards. Each is rebuilt by a client reopen and none is shared across connectors. Files, check run history and results stay on the host disk and never in memory alone. No state lives in a request handler.
- **Consistency.** Reads of tasks, check runs and ports read the state of this connector, and a caller reads its own write: a forward appears in the next list call, and a finished task appears in the next check list.
- **Timeouts, retries and idempotency.** Every process has a timeout or a kill path (`RM-WORKSPACE-PROCESSES-R001.4`, `RM-WORKSPACE-PROCESSES-R004.2`, `RM-WORKSPACE-PROCESSES-R002.3`). The only automatic retry is the language server restart with backoff from 1 s to 30 s and 20 percent jitter. Writes (`workspace_tasks_run`, `workspace_tasks_cancel`, `workspace_ports_forward`, `workspace_ports_unforward`) carry an idempotency key and repeat safely. The restart budget plays the part of the dead-letter queue: after 10 crashes the process rests in Failed.
- **Limits and shedding.** Arbora rate-limits per principal. The connector bounds work per workspace: 8 terminals, 4 debug sessions, 4 running and 16 queued tasks, 32 forwards. A refusal names the limit and nothing else is shed.
- **Circuit breaking.** The restart budget cuts off a crashing process. A failing check store write records `ingest.status` failed and does not stop the task.
- **Caches.** The task discovery cache expires after 5 s and refreshes on a manifest change, one scan at a time. No other cache exists. Build caches of a project stay on the host and belong to the project tools.
- **Placement.** Each workspace runs at one location, chosen by the host family. A desktop `local` host is reached through a reverse tunnel that the host opens outward; Arbora never dials in. No data of this family is split by key.

## Phase 2: Task approach

Tasks follow the rows, producer first. The launcher, the machines, the channel table and the identity wrapper come first. Terminals, language servers and the quality gates follow in stage S1. Tasks, results and ports follow in stage S2. Debug adapters come last in stage S4.

## Complexity Tracking

none

## Build contract

The repository pre-commit hooks apply: the spec group at commit and the secret-field gate at push. The pytest suite runs with `uv run pytest -q`. The `perf` CI lane runs `uv run pytest packages/workspace-host/tests/perf -q`. It fails the build when terminal echo p95 passes 30 ms on loopback or 100 ms through the 50 ms round-trip tunnel profile, when relay overhead p95 passes 5 ms, when first output p95 passes 300 ms, or when resident memory passes 128 MiB. Each test carries `# spec: <row ID>` above its definition. The bound test of `RM-WORKSPACE-PROCESSES-R002.2` keeps the name that the constitution gives, `relay_is_byte_transparent`.

## Production caller chain

Client frame -> Arbora `workspace.channel.open`, then `GET /api/v1/workspaces/{id}/channel/{kind}` upgraded with the one-use `channel_id` -> the SDK client adapter -> the SDK server runtime of this connector -> `packages/workspace-host/glebe_connector/processes/channels.py::register_all` handlers -> `TerminalManager`, `LanguageServers`, `DebugAdapters` or `TaskRunner` -> `Launcher.start` -> the child process. Operation calls enter as connector tools (`workspace.tasks.*`, `workspace_checks_list`, `workspace.ports.*`) -> `Api` methods in `packages/workspace-host/glebe_connector/api_client.py` -> the same managers. The delivering change records the file and line of each hop.

## Cross-repo seams

- `contracts/connector-channels.md`: provider `SCION-CONNECTOR-CONTROL-R945.1` and `SCION-CONNECTOR-CONTROL-R945.2`, consumer `RM-WORKSPACE-PROCESSES-R006.1`.
- `contracts/language-channel.md`: provider `RM-WORKSPACE-PROCESSES-R002.2`, consumer `IDE-EDITOR-R002.1`.
- `contracts/checkruns.md`: provider `RM-WORKSPACE-PROCESSES-R004.3`, consumers `IDE-EDITOR-R002.2` and `ARBORA-OPS-R996.8`.
- `contracts/host-services.md`: provider the host family rows `RM-WORKSPACE-HOST-R001.1`, `RM-WORKSPACE-HOST-R001.3`, `RM-WORKSPACE-HOST-R001.4`, `RM-WORKSPACE-HOST-R002.3`, `RM-WORKSPACE-HOST-R005.2`, `RM-WORKSPACE-HOST-R005.3`, `RM-WORKSPACE-HOST-R005.4` and `RM-WORKSPACE-HOST-R005.5`, consumer the rows of this family that cite them.
