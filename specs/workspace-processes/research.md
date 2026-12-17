# RM-WORKSPACE-PROCESSES — Research

This file records the unknowns behind the process rows and how each was settled. It describes capabilities and techniques, not products.

## Grounding

- Repository state: the family `RM-WORKSPACE-PROCESSES-R001` to `RM-WORKSPACE-PROCESSES-R007` is the first code of this repository, so no caller exists yet. Every code path in the rows is planned.
- Constitution: `.specify/memory/constitution.md:25` Article VI: WH-I (listener and import tests), WH-II (relay test), WH-III (trust before processes), WH-IV (secret references), WH-V (explicit machines), WH-VI (tenants) and the host limits.
- Repository rules: `AGENTS.md:18` (rules 2 to 4: reach Arbora only through the SDK, relay bytes, trust first).
- Host family rows in the same repository: `RM-WORKSPACE-HOST-R001.1` (workspace lifecycle), `RM-WORKSPACE-HOST-R001.3` (environment resolution), `RM-WORKSPACE-HOST-R001.4` (locations), `RM-WORKSPACE-HOST-R002.3` (confinement), `RM-WORKSPACE-HOST-R005.2` (secret references), `RM-WORKSPACE-HOST-R005.3` (audit), `RM-WORKSPACE-HOST-R005.4` (tenant isolation), `RM-WORKSPACE-HOST-R005.5` (`require_trusted`).
- Channel seam: `SCION-CONNECTOR-CONTROL-R945.1` (channel spec), `SCION-CONNECTOR-CONTROL-R945.2` (server runtime, replay ring, queue of 256 frames, heartbeat 15 s), `SCION-CONNECTOR-CONTROL-R945.3` (client adapter used by Arbora).
- Door rows: `ARBORA-OPS-R996.1` (operations map to connector tools of the same name), `ARBORA-OPS-R996.2` (channel endpoint and admission), `ARBORA-OPS-R996.3` (exec rights), `ARBORA-OPS-R996.7` (preview proxy), `ARBORA-OPS-R996.8` (run affected checks, consumer of check runs).
- Editor rows: `IDE-EDITOR-R002.1` (language client over the `lsp` channel), `IDE-EDITOR-R002.2` (problems from check results).
- Existing SDK precedent for sandboxed subprocess declarations and secret redaction: `SCION-CONNECTOR-CONTROL-R914.2` (stdio upstream roots) and `SCION-CONNECTOR-CONTROL-R025.7.2` (secret redaction).
- Ecosystem rule for toolchain calls: `PIPE-GATES-R113` (the `lean-boundary` gate).
- Host seam contract: `specs/workspace-processes/contracts/host-services.md:1`.
- Checkout allocation and gates stay with repository-manager: `RM-GOVERNANCE-R029` (containment proof).
- Data stores: the check run file of `RM-WORKSPACE-PROCESSES-R004.5` and the tool catalog file of `RM-WORKSPACE-PROCESSES-R002.1`, both planned in `data-model.md`.

## Assumptions

- A-1: The SDK channel spec can carry a `secret_bearing` mark so that the door never records frames of a kind. Status: decided D-1. Decision: the contract `contracts/connector-channels.md` requires the field from the SDK provider.
- A-2: The SDK replay ring lives as long as one channel, while a terminal lives until its process ends. Status: decided D-2. Decision: the terminal keeps its own 1 MiB scrollback.
- A-3: The workspace record of the host family carries `state`, `revision`, the root path and the tenant identity. Status: decided D-3. Decision: this family reads those fields through the workspace registry of the host family and holds no copy.
- A-4: Arbora reaches a forwarded port through the location's existing tunnel at the host-local target that the forward answer returns. Status: decided D-4. Decision: the connector records the forward and opens no listener.
- A-5: The test runners of the project can write JUnit XML to a path that the catalog entry names. Status: decided D-5. Decision: a catalog entry for a runner lands only after its reporter is checked, and each entry names the result arguments as data.
- A-6: The static analysis interchange format version 2.1.0 is an OASIS standard in JSON. Status: decided D-16. Decision: ingest accepts only version 2.1.0.
- A-7: The listening sockets of a process tree can be read on Linux by pid. Status: decided D-6. Decision: `psutil` provides them and the port test proves it on the build host.
- A-8: Every number in the rows is a starting default. Status: decided D-7. Decision: a measurement on the reference host replaces a default, in the same row, in the same change.

## Decisions

- D-1: The `terminal`, `lsp`, `dap` and `task` channels are secret-bearing, and the SDK channel spec gains a `secret_bearing` field. Reason: any secret a user prints crosses these channels, and the door must not record frames. Rejected: a connector-private list that the door would also need to read, which is a second mechanism.
- D-2: The terminal scrollback is separate from the SDK replay ring. Reason: the ring serves a short reconnect of one channel, and the scrollback serves a reattach after the channel closed. Rejected: one ring for both, because a closed channel drops its ring.
- D-3: This family reads the workspace record and never stores it. Reason: the host family owns the lifecycle. Rejected: a copy of the revision in the task store, which drifts.
- D-4: Port forward is a record and a target, not a listener. Reason: the constitution forbids a listener that Arbora does not front. Rejected: a connector-side proxy listener.
- D-5: Result arguments are catalog data, with placeholders `{junit}` and `{sarif}`. Reason: no code holds a literal command, which also satisfies the toolchain boundary. Rejected: runner-specific code paths.
- D-6: `psutil` reads sockets and process trees. Reason: it is maintained and covers the platforms of the locations. Rejected: parsing `/proc` files by hand.
- D-7: Starting numbers are limits with a named gate, and a measurement replaces them. Reason: the standard asks for it. Rejected: unmeasured caps.
- D-8: The family adds four refusal codes in the one taxonomy: `TASK_LIMIT`, `PORT_LIMIT`, `TERMINAL_FRAME_INVALID` and `CHECK_RESULT_INVALID`. It reuses `WORKSPACE_STATE_ILLEGAL` for an event with no edge in any of its three machines, `CHANNEL_RESUME_EXPIRED` for a terminal that is unknown or past retention, `CAPABILITY_ABSENT` for a catalog executable that is missing on this host, and the host code `PACK_NOT_ADMITTED` for a tool pack that is missing from the digest store or hashes to another digest. Reason: each new code names a limit or a malformed input that no existing code means. Rejected: one generic `INVALID` code, which loses the cause.
- D-9: Connector tools carry the names of the served operations with dots turned into underscores, as `contracts/host-services.md` of the host family and `ARBORA-OPS-R996.1` state. Reason: the door maps one operation to one tool. Rejected: one condensed tool per resource with a method argument, which the door would have to translate.
- D-10: The relay is a raw byte relay with no message framing. Reason: knowing a message boundary needs a read of the protocol header. The editor client builds messages from the stream. Rejected: framing each message in the connector, which breaks the rule that the connector reads no protocol bytes. The state frame is the connector's own report and holds no protocol content.
- D-11: A project override names a catalog entry id and never a command. Reason: a repository the user opens must not choose what runs. Rejected: a command string in the dev container file.
- D-12: Each terminal owns a serial event queue. Reason: it removes races between detach, exit and kill without locks across machines. Rejected: a lock per event, which allows reordering.
- D-13: A task run takes a task id and an idempotency key, never an argv. Reason: a terminal is the path for arbitrary commands, and it needs an elevation lease. Rejected: an argv in `workspace_tasks_run`.
- D-14: No operation exports a transcript. Reason: no served operation names one, and a transcript is secret-bearing. A policy sink needs its own row. Rejected: a gated export method that nothing serves.
- D-15: A debug adapter takes attach targets from its catalog template, and the connector does not read the attach request. Reason: it keeps the relay byte-transparent. Rejected: parsing the attach request to check the pid.
- D-16: Static analysis results use version 2.1.0 of the OASIS interchange standard, https://www.oasis-open.org/?p=5122. Reason: it is an open standard in JSON that analysis tools already write. Rejected: a connector-private result format.
- D-17: Bound test functions have no `test_` prefix and the plan states the collection setting. Reason: the constitution names the tests that way. Rejected: renaming the bound tests.
- D-18: Whether the SDK send call waits for room is the scion-sdk owner's to confirm in its own repository. Reason: no repository edits another owner's rows. Rejected: restating the SDK rows here.
- D-19: A review item resolved by a row of a sibling family or of another owner cites that row in its text and closes in this file by this decision. Reason: the readiness check resolves a closing row inside the one spec. Rejected: copying the foreign row.

## Gap sweep

- crud: RM-WORKSPACE-PROCESSES-R004.2
- consumers: RM-WORKSPACE-PROCESSES-R002.2
- config: RM-WORKSPACE-PROCESSES-R001.4
- docs: n/a: the spec files and `quickstart.md` are the documentation, and the family adds no user manual
- observability: RM-WORKSPACE-PROCESSES-R006.3
- security-privacy: RM-WORKSPACE-PROCESSES-R001.6
- performance: RM-WORKSPACE-PROCESSES-R007.1
- deploy: n/a: the connector deploys at the locations that the host family declares
- non-goals: n/a: the family adds no extension host, no transcript export and no code that interprets relayed bytes

## Contradictions

- same-repo: C-1 The constitution says the connector never reads relayed messages, and the registry asks for a capability report. Resolution: decided D-10. The state frame reports process facts only, and the client reads server capabilities from the relayed reply.
- cross-repo-index: C-2 The SDK channel spec of `SCION-CONNECTOR-CONTROL-R945.1` lists no secret mark. Resolution: decided D-1. The contract `contracts/connector-channels.md` states the added field. C-3 `ARBORA-OPS-R996.7` says the proxy reaches "the host port forward" and names no path. Resolution: decided D-4. The index service was unreachable (rate limit), so these rows were read from the sibling worktrees.
- constitution: C-4 The constitution forbids a listener that Arbora does not front, and a port forward looks like one. Resolution: decided D-4.
- ecosystem-boundaries: C-5 A table that maps a language id to a command resembles a decision catalog. Resolution: decided D-11. The catalog has one entry per language id and no ranking, scoring or choice among options, so it is data of this connector. The Lean toolchain boundary holds because no module has a literal toolchain command (`PIPE-GATES-R113`).

## Alternatives

- Run a full extension host for language support. Rejected: extension code would run on the host with the rights of the user, it needs a second trust model, and the language server protocol gives the same features with a byte relay.
- Let the editor start language servers by sending a command. Rejected: a repository would choose what runs, which D-11 forbids.
- Parse each language server message to add features in the connector. Rejected: the connector would hold language logic, which the constitution forbids (WH-II).
- Open a listener per forwarded port in the connector. Rejected: it breaks WH-I and D-4.
- Store terminal transcripts on disk for audit. Rejected: transcripts are secret-bearing (WH-IV) and no row names a sink.
- Run tasks from an argv that the caller sends. Rejected: D-13.
- Detect ports from the output of the process. Rejected: output is secret-bearing and a program prints any text. Sockets are the fact.

## Review

- Author: spec author agent for the processes family
- Reviewer: reviewer-workspace-host
- R-1 RM-WORKSPACE-PROCESSES-R006.3 contradicted RM-WORKSPACE-HOST-R005.5 on who calls the process APIs. Resolved in: RM-WORKSPACE-PROCESSES-R006.3 and RM-WORKSPACE-HOST-R005.5. Closed by: decided D-19.
- R-2 Tool names used dots (`workspace.tasks.run`), while the door maps dots to underscores. Closed by: RM-WORKSPACE-PROCESSES-R004.6, RM-WORKSPACE-PROCESSES-R005.3 and decision D-9.
- R-3 RM-WORKSPACE-PROCESSES-R004.6 spoke of two tools and listed five. Closed by: RM-WORKSPACE-PROCESSES-R004.6 and T029.
- R-4 The plan did not state the pytest collection setting for bound tests without a `test_` prefix. Closed by: decided D-17 and `plan.md` Testing.
- R-5 The route and the one-use ticket were absent. Resolved in: RM-WORKSPACE-PROCESSES-R006.1 and `contracts/connector-channels.md`. Open: `SCION-CONNECTOR-CONTROL-R945.1` has no `secret_bearing` field (decision D-1 relies on it). Closed by: decided D-19.
- R-6 The channel table used words outside the SDK spec and a presence limit of 16384 against the 4 KiB host row. Resolved in: `data-model.md` and RM-WORKSPACE-HOST-R007.2. Closed by: decided D-19.
- R-7 RM-WORKSPACE-PROCESSES-R001.3 refused only expiry and limit, yet RM-WORKSPACE-PROCESSES-R006.4 forbids another principal. Closed by: RM-WORKSPACE-PROCESSES-R001.3 (`WORKSPACE_FORBIDDEN`).
- R-8 No row told how a desktop `local` host is reached. Resolved in: RM-WORKSPACE-HOST-R001.4 and `plan.md` Placement. Closed by: decided D-19.
- R-9 The XML parser was unnamed and outside the host dependency list. Resolved in: `plan.md` and RM-WORKSPACE-HOST-R001.3 (`defusedxml`). Closed by: decided D-19.
- R-10 Terminal PTY use through `pty` conflicted with the single process gate. Resolved in: RM-WORKSPACE-PROCESSES-R001.2 and RM-WORKSPACE-HOST-R005.5 (`spawn` returns the master descriptor). Closed by: decided D-19.
- R-11 The reader pauses on a full queue, but `SCION-CONNECTOR-CONTROL-R945.2` refuses the next frame. Open: the scion-sdk owner must confirm that the send call waits for room, or the rows must expect `CHANNEL_BACKPRESSURE`. Closed by: decided D-18.
- R-12 No processes row said that a language server or debug adapter from an admitted tool pack starts from the host digest store. Resolved in: RM-WORKSPACE-PROCESSES-R002.1 and RM-WORKSPACE-PROCESSES-R003.1 (source `pack`, `PackStore.locate`, `PACK_NOT_ADMITTED`, bound tests), providing `RM-WORKSPACE-HOST-R005.6`. Closed by: decided D-19.
