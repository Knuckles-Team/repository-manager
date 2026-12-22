# RM-WORKSPACE-HOST — Implementation plan

Governing spec: [spec.md](spec.md). Rows: [requirements.md](requirements.md).

## Summary

The workspace host is one connector package, `glebe_connector`, that the SDK serves as MCP tools. It keeps the workspace record in a small SQLite store, confines every file call to the checkout root, starts every process through one trust-checked function and reports workspace facts through the accepted ingest contract. The door routes the `workspace.*` operations to it. The processes family adds terminals, language servers, debug adapters, tasks and ports on the same `spawn` gate.

## Technical Context

- **Language/Version**: Python 3.14 (floor 3.12)
- **Primary Dependencies**: scion-sdk, `watchfiles` (operating-system file notifier), `pathspec` (ignore-file matcher), `pycrdt` (collab documents, S4), `psutil` and `defusedxml` (used by the processes family); external tools: the reference container command line tool `devcontainer` and the standard search tool `rg`
- **Storage**: SQLite file in `WORKSPACE_STATE_DIR` for `workspace`, `trust`, `share` and `idempotency`; an append-only audit file per tenant; build caches under `cache/<workspace id>/`
- **Testing**: pytest with `python_functions = *` set in `packages/workspace-host/pytest.ini` for files `packages/workspace-host/tests/test_*.py`, with test modules that import modules and never bare functions; every test carries `# spec: <row ID>`; one served journey over stdio; a limits gate under `packages/workspace-host/tests/perf/`
- **Target Platform**: Linux hosts and containers; one host per tenant per location
- **Project Type**: connector (MCP server through the SDK)
- **Performance Goals**: first page of 100000 entries 300 ms p95, first search result over 500000 files 500 ms p95, 1 MiB read 50 ms p95, resume 10 s p95
- **Constraints**: no listener of its own, no git for worktrees, every process through `spawn`, no secret value in any output, peak load per host 200 file calls per second and 4 searches per workspace
- **Scale/Scope**: 10 rollups and 31 leaf rows; at most 64 workspaces per host

## Constitution Check

- WH-I One connector, no second door: pass. `RM-WORKSPACE-HOST-R009.1` opens no listener and the served journey asserts it.
- WH-II Relay, never interpret: pass. This family reads no relayed message; the watch, collab and presence kinds carry host-built records only.
- WH-III Trust before processes: pass. `RM-WORKSPACE-HOST-R005.5` routes every start through `spawn`.
- WH-IV A secret is a reference: pass. `RM-WORKSPACE-HOST-R005.2` resolves declared sources only, on the host, and returns nothing; `RM-WORKSPACE-HOST-R005.7` keeps the files of the host out of a child.
- WH-V Every lifecycle is an explicit machine: pass. `RM-WORKSPACE-HOST-R001.1` and `RM-WORKSPACE-HOST-R005.1` define the workspace and trust machines in `data-model.md`.
- WH-VI Tenants never share a process or a mount: pass. `RM-WORKSPACE-HOST-R005.4`.
- WH-VII Reuse the reference tools: pass. `RM-WORKSPACE-HOST-R001.3` checks the dependency list; search uses `rg`, environments use `devcontainer` and events use the operating-system notifier.
- WH-VIII One direction of dependency: pass. `RM-WORKSPACE-HOST-R010.1`, `RM-WORKSPACE-HOST-R010.2` and `RM-WORKSPACE-HOST-R010.3` fail a host that imports the manager, a spawn environment that holds a forge or release credential and a manager that imports the host.

## Project Structure

```text
packages/workspace-host/glebe_connector/__init__.py  api_client.py  auth.py  models.py  settings.py
packages/workspace-host/glebe_connector/lifecycle.py  store.py  checkout.py  environment.py  tools.py  location.py  idle.py  caches.py
packages/workspace-host/glebe_connector/files.py  confinement.py  limits.py  secret_paths.py  idempotency.py
packages/workspace-host/glebe_connector/watch.py  ignore.py  search.py
packages/workspace-host/glebe_connector/trust.py  spawn.py  isolation.py  access.py  secrets.py  audit.py  tenancy.py  facts.py
packages/workspace-host/glebe_connector/graph_root.py  collab.py  presence.py
packages/workspace-host/glebe_connector/processes/  (the processes family)
packages/workspace-host/pytest.ini
packages/workspace-host/glebe_connector/ontology/workspace.ttl
tests/  packages/workspace-host/tests/perf/  tests/support/  tests/vectors/
```

All of these paths are planned; the owning change adds them.

## Phase 0: Research

The unknowns and their resolutions are in [research.md](research.md).

## Phase 1: Design

- **Owner.** This connector owns the workspace record, files, watch, search, trust, secrets, audit and tenancy. Arbora owns admission and the channel endpoint. The repository manager owns worktrees. The engine owns facts and changesets.
- **Cohesion.** Files, confinement and limits change together and sit in `files.py`, `confinement.py` and `limits.py`. Trust, `spawn` and secrets change together because every start passes all three. Collab and presence change for another reason and stay in their own modules.
- **Dependency direction.** The package imports the SDK, `watchfiles`, `pathspec` and the standard library only. `files.py` never imports `trust.py`. `spawn.py` imports `trust.py`, `isolation.py` and `secrets.py`. `access.py` is the one owner check of the API and of the process family. Nothing imports `api_client.py` except the SDK entry.
- **Interface depth.** `spawn(workspace, argv, ...)` hides trust, the sandbox and secret resolution. Its call sites are `packages/workspace-host/glebe_connector/environment.py`, `packages/workspace-host/glebe_connector/search.py` and `packages/workspace-host/glebe_connector/processes/launcher.py` of the processes family. `confine(root, path)` hides the descriptor walk for `files.py` and `watch.py`. `CheckoutPort` has one call site and stays a concrete class with one method pair.
- **Special cases.** An Untrusted workspace refuses a process in the same way for search, environment and terminals: one check, no per-feature branch. A graph workspace uses the same file calls and adds one step before the write.
- **State.** The workspace and the trust are explicit machines with one transition function each (`data-model.md`). The connector keeps no other lifecycle flag.
- **Environment.** `WORKSPACE_TENANT`, `WORKSPACE_LOCATION`, `WORKSPACE_STATE_DIR`, `WORKSPACE_IDLE_S` (default 1800), `WORKSPACE_WATCH_QUEUE` (default 10000), `WORKSPACE_SECRET_SOURCES` (default none), `WORKSPACE_TOOL_PATHS` (default none), `WORKSPACE_NETWORK` (default and only value `none`), `WORKSPACE_MANAGER_TOKEN_REF` and the limit settings of `RM-WORKSPACE-HOST-R002.4` and `RM-WORKSPACE-HOST-R004.2`. Deployments vary only these settings.

### System design

- **Rate and latency.** A host serves at most 200 file calls per second and 4 concurrent searches per workspace. The budgets are in `RM-WORKSPACE-HOST-R008.1`.
- **State.** The host is a location agent. It keeps a local SQLite store, the audit file and build caches by design, because the checkout and the processes are local. Files of the project stay on the checkout, and the engine holds the durable facts.
- **Consistency.** A write returns a new `rev` and a following read returns that `rev`: a caller reads its own write.
- **Timeouts and retries.** Every call to the repository manager, the engine and the vault has a timeout (60 s, 30 s, 10 s). Retries cover retryable failures only, with backoff and jitter, in the SDK governed client.
- **Idempotency.** Open, write and mutation calls carry an idempotency key kept 600 s.
- **Rate limit and shedding.** The door limits each principal. The host adds the search concurrency cap and refuses with `SEARCH_LIMIT` first when loaded.
- **Circuit breaker.** The checkout port opens after 5 consecutive failures for 30 s (`RM-WORKSPACE-HOST-R001.2`).
- **Caches.** The host caches no listing or search result. Build caches are per workspace and deleted with the workspace.
- **Placement.** One host per tenant per location; the door routes by workspace id. No data split inside a host needs consistent hashing.

## Phase 2: Task approach

`tasks.md` holds one task line per leaf row, producer first: the workspace and trust machines, the `spawn` gate, confinement, then files, watch, search, secrets, audit, tenancy, environment, the surface and the served journey. Stage S2 and S4 rows follow the S1 rows.

## Complexity Tracking

none

## Build contract

The repository pre-commit hooks apply: `spec` and `secret-fields`, plus the connector hooks `ruff-format`, `connector-standard`, `tests-fast` and the `limits` CI job. Each row names its bound test. No suppression, no skip and no weakened test. The SDK-generated connector conformance checks, `surface_complete` among them, run with the host tests and are never switched off. `secret-fields` checks the served schemas for `x-secret-bearing`. Commands: `uv run pytest tests -q` and `uv run pytest packages/workspace-host/tests/perf -q`.

## Production caller chain

The door calls the connector tool for a served `workspace.*` operation (`ARBORA-OPS-R946.1`). The SDK entry `glebe-connector` (`pyproject.toml`, planned) → `scion_sdk/connector/__init__.py` `run` → `create_mcp_server` (`scion_sdk/mcp/server.py:109`) → `ActorBindingMiddleware` (`scion_sdk/mcp/actor_binding.py:101`) → `WorkspaceApi` method (`packages/workspace-host/glebe_connector/api_client.py`, planned) → the owning module. The effect boundary is the checkout directory, the local store and the processes started through `spawn`.

### Distribution and release

The host lives in `packages/workspace-host/` of this repository as the distribution `glebe-connector` (import `glebe_connector`, console script `glebe-connector`). The root `pyproject.toml` declares `[tool.pipelines] release-packages = ["packages/workspace-host", "."]`, so one tag publishes the host first and the manager second (`PIPE-RELEASE-R019.5`); a host version already on the index is skipped, and only the manager creates the release. The two processes share no import (`RM-WORKSPACE-HOST-R010`).

## Cross-repo seams

- Workspace operations: `contracts/arbora-workspace.md` (`RM-WORKSPACE-HOST-R009.1`).
- Checkout lease: `../development-governance/contracts/workspace-checkout.md` (`RM-WORKSPACE-HOST-R001.2`).
- Workspace facts: `contracts/engine-workspace-facts.md` (`RM-WORKSPACE-HOST-R005.1`, `RM-WORKSPACE-HOST-R009.2`).
- Graph-rooted workspace: `contracts/graph-rooted.md` (`RM-WORKSPACE-HOST-R006.1`, `RM-WORKSPACE-HOST-R006.2`).
- Connector SDK: `contracts/connector-sdk.md` (`RM-WORKSPACE-HOST-R009.1`).
- Channel declaration of the processes family: `contracts/host-channels.md` (`RM-WORKSPACE-HOST-R003.1`).
