# RM-WORKSPACE-HOST — Research

Capabilities and techniques only. Sources are given as bare addresses.

## Grounding

- Entry point: the SDK serves one declared connector as the single entry point of the `scion_sdk.connector` group (`scion_sdk/connector/__init__.py:1`, `SCION-CONNECTOR-CONTROL-R071`).
- Server factory: `create_mcp_server` (`scion_sdk/mcp/server.py:109`) registers one tool per client method (`SCION-CONNECTOR-CONTROL-R020`).
- Actor binding: tools that need an acting user are refused without one (`scion_sdk/mcp/actor_binding.py:101`, `SCION-CONNECTOR-CONTROL-R902`).
- Declaration and scopes: the server serves `connector://resources` with its scopes (`scion_sdk/mcp/declaration_resource.py:59`, `SCION-CONNECTOR-CONTROL-R075.2`).
- Ingest: a connector declares sources with `source_meta` (`scion_sdk/ingest/source_metadata.py:34`) and the runner checks the accepted contract (`scion_sdk/ingest/contract.py:55`, `SCION-SOURCE-INGEST-R017`).
- Credentials: references resolve through the scoped provider (`scion_sdk/credentials/resolution.py:32`, `SCION-CONNECTOR-CONTROL-R035`).
- Ordered progress for streamed results: `SCION-CONNECTOR-CONTROL-R050`.
- Checkout lease: the repository manager allocates worktrees through `WorktreeManager.add` (`repository_manager/worktree.py:261`); the workspace lease is `RM-GOVERNANCE-R040.1`; containment proof is `RM-GOVERNANCE-R029`.
- Virtual checkout stream: `ARBORA-OPS-R850` (route `/source/checkout`).
- Served operations and channels of the door: `ARBORA-OPS-R946.1`, `ARBORA-OPS-R946.3` and `ARBORA-OPS-R946.4`.
- Engine records: workspace kind `MEDULLA-SDLC-R040.1`, wiring `MEDULLA-SDLC-R040.2`, draft changesets `MEDULLA-SCM-R020.1`.
- Connector layout reference: `CONN-LEAN-MCP-R001` (one family, contracts, `plan.md` Phase 1) in the lean connector.
- Sibling family: `RM-WORKSPACE-PROCESSES-R006.1` declares the channel kinds.
- Data store: SQLite tables `workspace`, `trust` and `idempotency` (`data-model.md:1`).
- Contracts: `contracts/arbora-workspace.md:1`, `../development-governance/contracts/workspace-checkout.md:1`, `contracts/engine-workspace-facts.md:1`, `contracts/graph-rooted.md:1`, `contracts/connector-sdk.md:1`, `contracts/host-channels.md:1`.
- Existing rows of this spec: `RM-WORKSPACE-HOST-R001` to `RM-WORKSPACE-HOST-R009`.

## Capabilities studied

Capabilities and techniques that shaped the rows. No product is named.

- A project environment declared in a dev container file is built by a reference command line tool that is MIT licensed. The tool can print the merged configuration without running project lifecycle commands (https://github.com/devcontainers/cli and https://containers.dev/implementers/reference/).
- Toolchain files that projects already hold (a Rust toolchain file, a Python version file, a Node version file, a Lean toolchain file) name the version a project needs without a container.
- A shared CRDT document type with offline-capable sync and a server-side port serves one document per open file (https://github.com/yjs/yjs).
- Static analysis results and JUnit XML are the result formats of the processes family; this family does not parse them.
- The language server protocol and the debug adapter protocol are relayed by the processes family (https://microsoft.github.io/language-server-protocol/).

## Assumptions

- A-1: The reference container tool can read the merged configuration without running lifecycle commands. Status: decided D-1. Decision: environment resolution calls `read-configuration` first and `up` only for a `container` source, both through `spawn`; the first test fixture proves the read does not run project code.
- A-2: Most projects that opt into containers hold one dev container file at the root or in `.devcontainer/`. Status: decided D-2. Decision: resolution reads both places in that order and refuses `ENVIRONMENT_UNRESOLVED` for a malformed file.
- A-3: The operating-system notifier library reports renames and overflows. Status: decided D-3. Decision: the watch row carries an explicit overflow path (`RM-WORKSPACE-HOST-R003.2`) and a test forces it.
- A-4: The standard search tool honours ignore files and exposes JSON output. Status: decided D-4. Decision: `RM-WORKSPACE-HOST-R004.1` pins the tool version in the dependency list check and the search test covers the ignore rules.
- A-5: The licence of each runtime dependency is permissive. Status: decided D-5. Decision: the dependency list check of `RM-WORKSPACE-HOST-R001.3` records the licence of each pinned library and fails on a change of licence at a major version.
- A-6: A host may run as one operating-system identity or inside one container per tenant. Status: decided D-6. Decision: `RM-WORKSPACE-HOST-R005.4` makes one host serve one tenant and checks the process identity at start.
- A-7: The repository manager ships `rm_workspace_checkout` before the host opens a workspace. Status: decided D-7. Decision: `RM-WORKSPACE-HOST-R001.2` depends on `RM-GOVERNANCE-R040.1` and stays unlanded until that row lands.

## Decisions

- D-1: Read the merged configuration first. Reason: reading runs no project code, so the Untrusted state loses nothing it should keep. Rejected: running `up` to learn the configuration.
- D-2: Look in the root and in `.devcontainer/`. Reason: both are standard places. Rejected: a host-specific location setting.
- D-3: Overflow is a first-class event. Reason: a lost queue silently stales the editor. Rejected: ignoring overflow and relying on a periodic rescan.
- D-4: Search runs as a pinned external tool with `--no-config`. Reason: a maintained tool does it better than custom code (constitution article WH-VII). Rejected: an in-process search.
- D-5: Check licences in a gate. Reason: a licence change at a major version must fail the build. Rejected: a manual licence review.
- D-6: One host per tenant. Reason: an operating-system identity or a container is the strongest boundary the host can check. Rejected: one host that switches identity per request.
- D-7: Land `RM-WORKSPACE-HOST-R001.2` after the manager row. Reason: the host must not run git for worktrees. Rejected: a fallback that runs git in the host.
- D-8: Trust is enforced from the host table and reported to the engine. Reason: the host starts the process and must decide without a network call. Rejected: reading trust from the engine on each start.
- D-9: Search and environment resolution are processes and need trust. Reason: the constitution says no process starts in an Untrusted workspace, and the surface is smaller. Rejected: a trust exemption for fixed host tools.
- D-10: Secret references resolve through the SDK credential provider scoped to this connector. Reason: it already scopes by connector and never returns a reusable value. Rejected: a connector-owned vault client.
- D-11: The part id has no hyphen: `conn.infra.repository-manager.workspacehost`. Reason: the part gate accepts dotted lower-case segments of letters and digits. Rejected: a hyphenated segment.
- D-12: Audit events are pulled by the door through `workspace_audit_list`. Reason: the host opens no listener and the door owns the identity audit chain. Rejected: the host pushing events.
- D-13: Facts report the host-side workspace record through the read `workspace_facts`, which a service principal may call and which returns the nine allow-listed fields of the caller's tenant. Reason: the ingest declaration reads from a read tool, and the ingest runner is a service while `workspace_list` is human-only. Rejected: letting a service call `workspace_list`.
- D-14: Test functions have no `test_` prefix, as the constitution names them. Reason: the constitution binds these names. Rejected: renaming the constitution tests.
- D-15: The host is a second distribution of this repository, not a repository. Reason: one repository publishes every package built from its source, and the host's tenant-identity process has its own entry point but no release cadence of its own. Rejected: a separate workspace connector repository.
- D-16: The host never imports the manager, and a deployment gives it no forge or release credential. Reason: the host runs as the tenant's identity at each location, and the manager keeps the credentials; the checkout lease is the only seam (`RM-GOVERNANCE-R040.1`). Rejected: a shared helper module imported by both.
- D-17: Rows of another owner are aligned by that owner, in its own repository. Reason: no repository edits another owner's rows (the `R-16` and `R-4` items). Rejected: restating the arbora or scion-sdk rows here.
- D-18: A review item resolved by a row of a sibling family or of another owner cites that row in its text and closes in this file by this decision. Reason: the readiness check resolves a closing row inside the one spec. Rejected: copying the foreign row.
- D-19: A process runs in a sandbox of kernel namespaces, built by an installed sandbox tool, and a host that cannot provide it starts none. Reason: an environment allowlist alone leaves the files, sockets and processes of the host in reach of repository code. Rejected: a separate operating-system user per start, because it needs a privileged host; a setting that turns the sandbox off, because an unsafe default would follow it.
- D-20: The git link of a checkout is read-only for a child and for the file tools. Reason: the manager runs git through that link with its own identity, so a changed link could point it at foreign configuration and hooks. Rejected: mounting the shared repository directory for a child, because it holds the branches of every lane.
- D-21: Trust of a repository covers the branches of its own remote and nothing else. Reason: a pull request branch from a fork is code of a stranger. Rejected: trust by branch name, because a fork chooses its names.
- D-22: A secret source is declared by the deployment, not by the caller. Reason: a list of forbidden names never ends. The closed names stay as a second check on that declaration. Rejected: a deny list alone.
- D-23: A stranger gets the answer of an unknown workspace. Reason: another answer confirms that the identifier exists. Rejected: `WORKSPACE_FORBIDDEN` for a stranger.

## Workspace host move

Decision: there is no workspace-connector repository. The host moves into the repository-manager repository as the distribution `glebe-connector` (import `glebe_connector`, console script `glebe-connector`) in `packages/workspace-host/`, released with the manager through `[tool.pipelines] release-packages = ["packages/workspace-host", "."]` (PIPE-RELEASE-R019.5).

| Kind | Old | New |
|---|---|---|
| Spec id prefix (host) | `CONN-WORKSPACE-CONNECTOR-HOST` (rows `-R001` to `-R009.3`, numbers unchanged) | `RM-WORKSPACE-HOST` (adds `-R010`, `-R010.1`, `-R010.2`, `-R010.3`) |
| Spec id prefix (processes) | `CONN-WORKSPACE-CONNECTOR-PROCESSES` (rows unchanged) | `RM-WORKSPACE-PROCESSES` |
| Prefix of the whole family (e.g. `rows` lists, owner maps) | `CONN-WORKSPACE-CONNECTOR-` | `RM-WORKSPACE-` |
| Repository | `workspace-connector` (`Knuckles-Team/workspace-connector`) | `repository-manager` (`Knuckles-Team/repository-manager`), no new repository |
| Spec directories | `specs/host`, `specs/processes` | `specs/workspace-host`, `specs/workspace-processes` |
| Spec URLs | `https://github.com/Knuckles-Team/workspace-connector/tree/main/specs` | `https://github.com/Knuckles-Team/repository-manager/tree/main/specs` |
| Distribution and connector identity | `workspace-connector` | `glebe-connector` |
| Import package | `workspace_connector` | `glebe_connector` |
| Code paths | `workspace_connector/<module>.py` | `packages/workspace-host/glebe_connector/<module>.py` |
| Test paths | `tests/<file>` | `packages/workspace-host/tests/<file>` (bound test names unchanged) |
| Entry point (connector group) | `workspace-connector = "workspace_connector:connector"` | `glebe-connector = "glebe_connector:connector"` |
| Console script | `workspace-connector` | `glebe-connector` |
| Part id, host | `conn.dev.workspaceconnector.host` | `conn.infra.repository-manager.workspacehost` |
| Part id, processes | `conn.dev.workspaceconnector.processes` | `conn.infra.repository-manager.workspaceprocesses` |
| Registry top-level part | `conn.dev.workspaceconnector` (registry.json repository `workspace-connector`, `pages_node` entry, model.json "Developer workspaces" group) | none: remove; the parts are children of `conn.infra.repository-manager` |
| Component line | `Workspace connector` | `Workspace host` (host), `Workspace processes` (processes) |
| Owner / Provider / Consumer repository name | `workspace-connector` | `repository-manager` |
| Constitution articles | `R-I` to `R-VII` of the workspace-connector constitution | `WH-I` to `WH-VII` plus new `WH-VIII` in Article VI of the repository-manager constitution |

New rows: `RM-WORKSPACE-HOST-R010` (rollup), `R010.1` (host imports nothing from `repository_manager`, one connector entry point, `release-packages`), `R010.2` (spawn environment allowlist, no forge or release credential; refuses `WORKSPACE_FORBIDDEN`), `R010.3` (manager imports nothing from the host). They cite `RM-GOVERNANCE-R040.1` and `PIPE-RELEASE-R019.5`.

## Gap sweep

- crud: RM-WORKSPACE-HOST-R001.1 (create, read, update and delete of the workspace record) and RM-WORKSPACE-HOST-R002.5 (files)
- consumers: RM-WORKSPACE-HOST-R009.1 (the door and every interface read the tools) and RM-WORKSPACE-HOST-R009.2 (the engine reads the facts)
- config: RM-WORKSPACE-HOST-R001.4 (location and settings) and RM-WORKSPACE-HOST-R001.5 (idle time)
- docs: RM-WORKSPACE-HOST-R009.3 (the quickstart names the served journey and the limits command)
- observability: RM-WORKSPACE-HOST-R005.3 (audit events) and RM-WORKSPACE-HOST-R008.1 (measured limits)
- security-privacy: RM-WORKSPACE-HOST-R005.2 (secrets) and RM-WORKSPACE-HOST-R005.5 (trust)
- performance: RM-WORKSPACE-HOST-R008.1 (limits gate) and RM-WORKSPACE-HOST-R001.5 (resume 10 s p95)
- deploy: RM-WORKSPACE-HOST-R001.4 (one host per location) and RM-WORKSPACE-HOST-R005.4 (one host per tenant)
- non-goals: RM-WORKSPACE-HOST-R005.5 (no process outside `spawn`; terminals, language servers, debug adapters, tasks and ports belong to the processes family)

## Contradictions

- same-repo: C-1 trust storage: the registry text says trust is stored with the workspace fact in the engine, while `RM-WORKSPACE-HOST-R005.1` enforces from a host table. Resolution: decided D-8.
- same-repo: C-2 the constitution says no process starts in an Untrusted workspace, while search and environment resolution are useful before a grant. Resolution: decided D-9.
- cross-repo-index: C-3 the design names the door's credential broker for secrets, while the SDK exposes a scoped credential provider (`SCION-CONNECTOR-CONTROL-R035`). Resolution: decided D-10.
- cross-repo-index: none found for the ID spellings; the foreign IDs of `ARBORA-OPS-R946`, `RM-GOVERNANCE-R040`, `MEDULLA-SDLC-R040` and `MEDULLA-SCM-R020` are rows that the sibling authors add in the same program, and the index run is recorded in the report of this change.
- constitution: C-4 article WH-VII lists three reference tools while the dependency list also holds an ignore-file matcher. Resolution: decided D-4.
- ecosystem-boundaries: C-5 the part id of the registry (`conn.dev.workspace-connector`, now retired with that repository) is not a valid part id. Resolution: decided D-11.

## Alternatives

- A host process per workspace that holds no shared state. Rejected: it multiplies startup cost and the state table already gives one transition function.
- Run the search tool outside the trust check because it runs no project code. Rejected: the constitution has no exemption and one check is simpler to prove (D-9).
- Serve files through the repository manager. Rejected: the manager keeps worktrees and gates, and files are a different change rate.
- Write file content straight to the target path. Rejected: a crash would leave a partial file; the atomic rename avoids it.
- Watch the whole tree recursively. Rejected: a 100000-file tree exhausts notifier handles; the host watches only open directories.
- A custom environment description format. Rejected: the dev container file and toolchain files already exist (D-1, D-2).
- Push audit events to the door. Rejected: the host opens no listener and pull keeps the door the owner of the chain (D-12).

## Review

- Author: spec-author-host
- Reviewer: reviewer-workspace-host
- R-1 Rows used `PATH_ESCAPES_ROOT`, while the existing refusal is `PATH_ESCAPE`. Closed by: RM-WORKSPACE-HOST-R002.3 and decision 7.1.
- R-2 The contract `workspace-processes/contracts/host-services.md` named five calls that no host row or plan file provided (`WorkspaceRegistry`, `workspace.py`, `resolve_environment`, `resolve_secret_refs`, `emit_audit`, `read_confined`). Closed by: RM-WORKSPACE-HOST-R001.1, RM-WORKSPACE-HOST-R001.3, RM-WORKSPACE-HOST-R002.3, RM-WORKSPACE-HOST-R005.2, RM-WORKSPACE-HOST-R005.3, RM-WORKSPACE-HOST-R005.4, RM-WORKSPACE-HOST-R005.5 (the contract now names the real symbols and adds `spawn`).
- R-3 No row said how a desktop `local` host is reached. Closed by: RM-WORKSPACE-HOST-R001.4 and decision 7.6; `contracts/arbora-workspace.md` repeats it.
- R-4 The route, the one-use ticket and `secret_bearing` were not spelled in the channel seams. Resolved in: `contracts/host-channels.md` and RM-WORKSPACE-PROCESSES-R006.1 (route `GET /api/v1/workspaces/{id}/channel/{kind}`, ticket 30 s). Open: `SCION-CONNECTOR-CONTROL-R962.1` lists no `secret_bearing` field and uses other direction and framing words. The scion-sdk owner must add the field. Closed by: decided D-17. Closed by: decided D-18.
- R-5 RM-WORKSPACE-HOST-R001.3 allowed only `watchfiles` and `pathspec`, but RM-WORKSPACE-HOST-R007.1 needs `pycrdt` and the processes family needs `psutil` and an XML parser. The dependency test could never pass. Closed by: RM-WORKSPACE-HOST-R001.3.
- R-6 RM-WORKSPACE-HOST-R005.5 made `spawn` the only process API, while the processes family made its launcher the only spawner. Resolved in: RM-WORKSPACE-HOST-R005.5 and RM-WORKSPACE-PROCESSES-R006.3 (the launcher calls `spawn`). Closed by: decided D-18.
- R-7 A trust Revoke left running processes alive. Closed by: RM-WORKSPACE-HOST-R005.5 (kill within 6 s, new test).
- R-8 The audit kinds `pack.admit` and `workspace.refused` had no emitter. Resolved in: RM-WORKSPACE-HOST-R005.3 (seven kinds). `ARBORA-OPS-R946.9` now says the door fetches and hashes the pack, and the host loads it by digest. Closed by: RM-WORKSPACE-HOST-R005.6 (the host stores bytes under their digest and fetches nothing). Closed by: decided D-18.
- R-9 Nothing stopped terminals and tasks when a workspace stops. Closed by: RM-WORKSPACE-HOST-R001.1 (stop hooks, new test).
- R-10 RM-WORKSPACE-HOST-R001.3 stored no environment data, yet the processes family reads dev container `customizations`. Closed by: RM-WORKSPACE-HOST-R001.3 (`ResolvedEnvironment` in memory).
- R-11 A call for another location had no named code. Closed by: RM-WORKSPACE-HOST-R001.4. A fifth search had no outcome text. Closed by: RM-WORKSPACE-HOST-R004.2.
- R-12 The checkout stream answers an unknown ref with `INVALID_ARGUMENT`, not `REVISION_NOT_ON_CHAIN`. Closed by: RM-WORKSPACE-HOST-R006.1 (the host maps it).
- R-13 `python_functions = *` collects imported functions, so test modules could collect extra names. Closed by: decided D-14, `plan.md` Testing and `test-spec.md` (module imports and a collection check). The setting is stated in `plan.md` and `test-spec.md`.
- R-14 The tool list omitted the task, check and port tools and the door-served `workspace.channel.open`. Closed by: RM-WORKSPACE-HOST-R009.1.
- R-15 Unverified from sources: the `pycrdt` and Yjs update compatibility, the claim that `read-configuration` runs no lifecycle command, and the `rg --json` event shape. Closed by: RM-WORKSPACE-HOST-R007.1 and RM-WORKSPACE-HOST-R001.3 (each has a test fixture that decides it). The 4096 tree calls and 100000 entries of the checkout stream were checked in the arbora plan.
- R-16 Cross-repo, not fixable here: `ARBORA-OPS-R946.2` depends on the host file row instead of the channel declaration, and `ARBORA-OPS-R946.3` writes terminal receipts itself while the host serves audit events by pull. Closed by: decided D-17 (the arbora owner aligns the two rows in its own repository).
- R-17 The graph-rooted seam sent file content in `SubmitDraft`, while the engine takes blob digests. Closed by: RM-WORKSPACE-HOST-R006.2 and `contracts/graph-rooted.md`.
- R-18 The checkout seam named `lease_id` and no fence token, while `RM-GOVERNANCE-R040.1` uses `checkout_id` and `fence_token`. Closed by: RM-WORKSPACE-HOST-R001.2 and `contracts/repository-manager-checkout.md` (manager decision D-4).
- R-19 Arbora needs the fence token for `workspace.vcs.*`, and only the host holds it. Resolved in: RM-WORKSPACE-HOST-R001.2 (tool `workspace_checkout_ref`, door only). Open: `ARBORA-OPS-R946.1` must call it before each `rm_workspace_vcs` call. Closed by: decided D-18.
- R-20 Workspace facts held no ordering key but `updated_at`. Resolved in: RM-WORKSPACE-HOST-R009.2 (field `rev`, matching `MEDULLA-SDLC-R040.2`). Closed by: decided D-18.
- R-21 Reconcile check: `if_match` is the only write param and `rev` is a result field in every row and contract, and `PATH_ESCAPES_ROOT` survives only in R-1 as history. Closed by: RM-WORKSPACE-HOST-R002.2.
