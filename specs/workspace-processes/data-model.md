# RM-WORKSPACE-PROCESSES — Data model

Governing spec: [spec.md](spec.md). Rows: [requirements.md](requirements.md).

## Entities

| Entity | Fields | Held where |
|---|---|---|
| `Terminal` | `terminal_id`, `workspace_id`, `principal`, `shell_id`, `state`, `cols`, `rows`, `mark` (a monotonic reading that the detach timeout and the retention read), `exit` (`code` or `signal`) | Memory of the connector |
| `Scrollback` | A byte ring of 1048576 bytes per terminal | Memory only, never on disk |
| `ToolCatalogEntry` | `id`, `language_ids`, `argv`, `exe`, `env_allow`, `rss_limit_mib`, `attach_argv`, `source` (`builtin` or `pack`), `pack`, `digest`, `kind` (`language`, `adapter`, `shell`, `task`), `results_args` | `packages/workspace-host/glebe_connector/processes/catalog/tools.toml` (planned) |
| `RelayProcess` | `workspace_id`, `entry_id`, `state`, `restarts`, `crash_times`, `started_at`, `last_exit` | Memory of the connector |
| `TaskDef` | `task_id` (`<source>:<name>`), `name`, `source`, `kind` (`run`, `test`, `build`, `lint`), `template_id` | Computed on a scan, cached 5 s |
| `TaskRun` | `run_id`, `task_id`, `workspace_id`, `principal`, `state`, `started_at`, `ended_at`, `exit` | Memory, last 200 runs per workspace |
| `CheckRun` | See the closed record below | `sqlite3` file in the connector state directory |
| `ForwardRecord` | `forward_id`, `workspace_id`, `port`, `principal`, `visibility` (`private`), `created_at` | Memory of the connector |
| `StartSpec` | `kind`, `argv`, `cwd`, `env_names`, `secret_refs`, `limits`, `pty`, `capture`, `env` (defined in `packages/workspace-host/glebe_connector/spawn.py`, because the host family cannot import the processes family) | Passed to the launcher, never stored |

## Closed record: CheckRun

Every `CheckRun` carries `schema_version` 1. A reader refuses a higher value.

| Field | Type | Bounds and meaning |
|---|---|---|
| `check_id` | string | Unique id of the run record |
| `workspace_id` | string | The workspace of the task |
| `kind` | string | `task` or `test`. The engine writes `gate` records elsewhere |
| `task_id` | string | The task that produced it |
| `name` | string | Task name, at most 200 characters |
| `state` | string | `Succeeded`, `Failed` or `Cancelled` |
| `started_at`, `ended_at` | string | UTC timestamps |
| `exit_status` | integer or null | Process exit code |
| `signal` | string or null | Signal name when a signal ended the process |
| `counts` | object | `passed`, `failed`, `errored`, `skipped`, each an integer |
| `cases` | array | At most 1000 failed or errored cases: `suite`, `name`, `classname`, `outcome`, `time_s`, `message` (secret-bearing, at most 2048 characters) |
| `findings` | array | At most 5000 findings: `rule_id`, `level` (`error`, `warning`, `note`, `none`), `message` (secret-bearing, at most 1024 characters), `path` (workspace-relative), `start_line`, `start_col`, `end_line`, `end_col`, `tool` |
| `truncated` | boolean | True when a list was cut at its bound |
| `ingest` | object | `status` (`ok`, `none` or `failed`) and `error` (a refusal code or null) |
| `results_digest` | string | SHA-256 of the ingested result files, or null |

## Channel kinds and specs

The handshake lists a kind only after its handler is registered. Direction and framing use the SDK values of `SCION-CONNECTOR-CONTROL-R945.1`. The `secret_bearing` column is a field that the SDK must add to that spec. The lsp, dap and task frames carry tags in their content.

| Kind | Direction | Framing | Max message | Resumable | Replay bytes | Idle timeout | Scope | Secret-bearing | Owner |
|---|---|---|---|---|---|---|---|---|---|
| `watch` | `host_to_client` | `json` | 262144 | yes | 262144 | 300 s | `workspace:read` | no | RM-WORKSPACE-HOST-R003 |
| `terminal` | `both` | `binary` | 65536 | yes | 1048576 | 3600 s | `workspace:exec` | yes | RM-WORKSPACE-PROCESSES-R001 |
| `lsp` | `both` | `binary` | 65536 | yes | 1048576 | 3600 s | `workspace:exec` | yes | RM-WORKSPACE-PROCESSES-R002 |
| `dap` | `both` | `binary` | 65536 | yes | 1048576 | 3600 s | `workspace:exec` | yes | RM-WORKSPACE-PROCESSES-R003 |
| `task` | `host_to_client` | `binary` | 65536 | yes | 1048576 | 3600 s | `workspace:exec` | yes | RM-WORKSPACE-PROCESSES-R004 |
| `collab` | `both` | `binary` | 1048576 | yes | 4194304 | 300 s | `workspace:write` | no | RM-WORKSPACE-HOST-R007 |
| `presence` | `both` | `json` | 4096 | no | 0 | 60 s | `workspace:read` | no | RM-WORKSPACE-HOST-R007 |

## Terminal frames

The first byte is the tag. The rest is the payload.

| Tag | Direction | Payload |
|---|---|---|
| `0x00` data | both | Raw bytes, at most 65535 |
| `0x01` resize | client to server | Two unsigned 16-bit big-endian integers: columns 1 to 1000, rows 1 to 500 |
| `0x02` exit | server to client | One byte kind (`0` code, `1` signal), then a signed 32-bit big-endian number |
| `0x03` replay-begin | server to client | Unsigned 64-bit big-endian count of dropped bytes |
| `0x04` replay-end | server to client | Empty |

Any other tag, or a resize outside the range, is refused with `TERMINAL_FRAME_INVALID`.

## Language and debug frames

The first byte is the tag. Tag `0x00` carries raw bytes of the relayed process in both directions and is never read. Tag `0x01` carries a state frame from server to client: one byte state (`0` Starting, `1` Running, `2` Backoff, `3` Failed, `4` Stopped), an unsigned 32-bit restart count, an unsigned 32-bit resident memory in MiB, and, in Failed, the last 65536 bytes of standard error.

## Task frames

The first byte is the tag. Tag `0x00` is standard output bytes and tag `0x01` is standard error bytes, both server to client. Tag `0x02` is the final state: one byte (`0` Succeeded, `1` Failed, `2` Cancelled) and a signed 32-bit exit code.

## State machine: terminal

One machine per terminal. A serial event queue per terminal orders the events, so two events never run at once. `Kill` is one event; the caller kill (`TerminalManager.kill`) and the workspace close (`TerminalManager.kill_all`) both post it. `SpawnFailed` ends in Exited with the reason `spawn_failed`. A client that attaches to an Exited terminal within 300 s reads the retained scrollback and exit frame; that read is no event and leaves the state unchanged.

| From | Event | To |
|---|---|---|
| Starting | Started | Running |
| Starting | SpawnFailed | Exited |
| Starting | Kill | Killed |
| Running | ClientDetached | Detached |
| Running | ProcessExited | Exited |
| Running | Kill | Killed |
| Detached | ClientAttached | Running |
| Detached | ProcessExited | Exited |
| Detached | Kill | Killed |
| Detached | DetachTimeout | Killed |

Initial: Starting
Terminal: Exited, Killed
Refusal: `WORKSPACE_STATE_ILLEGAL` for an event that has no edge; the state stays unchanged.
Illegal pairs: every pair not in the table. From Starting: ClientDetached, ClientAttached, ProcessExited, DetachTimeout. From Running: Started, SpawnFailed, ClientAttached, DetachTimeout. From Detached: Started, SpawnFailed, ClientDetached. From Exited: every event. From Killed: every event.

## State machine: task

One machine per task run. `Cancel` carries a cause: `caller` or `workspace_closed`. `StartFailed` covers a refused or failed process start.

| From | Event | To |
|---|---|---|
| Queued | SlotGranted | Running |
| Queued | StartFailed | Failed |
| Queued | Cancel | Cancelled |
| Running | ExitZero | Succeeded |
| Running | ExitNonZero | Failed |
| Running | TimedOut | Failed |
| Running | Cancel | Cancelled |

Initial: Queued
Terminal: Succeeded, Failed, Cancelled
Refusal: `WORKSPACE_STATE_ILLEGAL` for an event that has no edge; the state stays unchanged.
Illegal pairs: every pair not in the table. From Queued: ExitZero, ExitNonZero, TimedOut. From Running: SlotGranted, StartFailed. From Succeeded: every event. From Failed: every event. From Cancelled: every event.

## State machine: relay-process

One machine per relayed process: a language server or a debug adapter. The restart budget is data of the channel kind: a language server holds 10 crashes in 10 min, a debug adapter holds 0. `CrashedWithBudget` and `CrashedNoBudget` are the two outcomes of that budget check.

| From | Event | To |
|---|---|---|
| Starting | Spawned | Running |
| Starting | CrashedWithBudget | Backoff |
| Starting | CrashedNoBudget | Failed |
| Starting | StopRequested | Stopped |
| Running | CrashedWithBudget | Backoff |
| Running | CrashedNoBudget | Failed |
| Running | StopRequested | Stopped |
| Backoff | BackoffElapsed | Starting |
| Backoff | StopRequested | Stopped |
| Failed | ClientOpened | Starting |
| Failed | StopRequested | Stopped |

Initial: Starting
Terminal: Stopped
Refusal: `WORKSPACE_STATE_ILLEGAL` for an event that has no edge; input bytes that arrive while the state is not Running are discarded and answered with a state frame.
Illegal pairs: every pair not in the table. From Starting: BackoffElapsed, ClientOpened. From Running: Spawned, BackoffElapsed, ClientOpened. From Backoff: Spawned, CrashedWithBudget, CrashedNoBudget, ClientOpened. From Failed: Spawned, CrashedWithBudget, CrashedNoBudget, BackoffElapsed. From Stopped: every event.
