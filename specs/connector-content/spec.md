# CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT — The connector serves its packaged content

Component: Connector content and served tools
Part: conn.infra.repository-manager — repository-manager

Owner: repository-manager. Cross-repo IDs: `SCION-CONNECTOR-CONTROL-R071`, `SCION-CONNECTOR-CONTROL-R073`, `SCION-SOURCE-INGEST-R004.15`, `SCION-REPOSITORY-TRANSPORT-R001`, `SCION-REPOSITORY-TRANSPORT-R002`, `MEDULLA-SDLC-R012`, `MEDULLA-SCM-R004`.

## Outcome

The `repository-manager-mcp` server serves its packaged skills, prompts and ontology to any client with no wiring of its own, and serves the repository index and hydration tools and the graph-backed code reads that the fleet needs from this connector.

## Scope

Owner: `repository-manager`, one external system: the Git repositories of the registered workspace. The code is `repository_manager/mcp_server.py` (server build), `repository_manager/mcp_tools/` (tool registrars) and `pyproject.toml` (connector identity). The SDK owns state, paging, receipts and the transport; the engine owns the graph. Non-goals: the connector holds no engine call of its own and no second paging or state implementation.

Why a spec: the connector's content and served tools are owned here and nowhere else. Search: `git grep -n "CONNECTOR-CONTENT" -- specs` finds only this spec.

## User Scenarios & Testing

### User Story 1 - A client lists the packaged content (Priority: P1)

The user is any MCP client. The outcome is the skills, ontology and prompts of the package without extra configuration.

**Acceptance scenarios**

1. **Given** the package is installed, **When** a client calls `resources/list`, **Then** the result includes `skill://` and `ontology://repository-manager/` entries.
2. **Given** the package carries a prompt file, **When** a client calls `prompts/list`, **Then** the prompt is listed.

Independent test: the bound test of `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R001`.

### User Story 2 - The SDK indexes and hydrates a repository through the connector (Priority: P2)

The user is the connector worker or the arbora fleet caller. The outcome is changed-file index pages and a hydrated revision with a receipt.

**Acceptance scenarios**

1. **Given** a fixture repository with two edited files and a previous index state, **When** the worker calls `index_repository`, **Then** the page lists those two files only.
2. **Given** a registered repository and a resolvable ref, **When** a caller calls `rm_repository_hydrate`, **Then** the receipt names the revision, the batch count and the manifest digest.
3. **Given** an unregistered repository or an unresolvable ref, **When** a caller calls `rm_repository_hydrate`, **Then** the tool refuses with `REPOSITORY_UNKNOWN` or `REF_UNRESOLVED` and writes nothing.

Independent test: the planned tests of `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R002` and `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R003`.

### User Story 3 - Code reads come from the graph (Priority: P3)

The user is an agent reading a repository's code. The outcome is a read from the engine, not from a local clone, when the engine holds the repository.

**Acceptance scenarios**

1. **Given** the engine holds the repository, **When** the agent reads a tree or blame, **Then** the answer comes from the engine and no local clone is touched.
2. **Given** the engine does not hold the repository, **When** the agent reads a tree, **Then** the registered clone answers.

Independent test: the planned test of `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R004`.

### User Story 4 - A caller can trust the hint of a tool (Priority: P1)

The user is an agent or a gateway that decides from the hints whether a call needs a person. The outcome is that a tool marked as a read changes nothing, an ordinary write loses no work and sends nothing, and every other change waits for confirmation.

**Acceptance scenarios**

1. **Given** the built server, **When** a client lists the tools, **Then** each is a read, or a destructive tool with `confirm`.
2. **Given** a tool that changes something, **When** it is called without confirmation, **Then** it refuses and nothing changes.
3. **Given** a workspace manifest with one checkout, **When** a client calls a bulk tool, **Then** the tool works on that checkout.

Independent test: the bound tests of `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020` and `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R021`.

## Requirements

- **FR-001**: The server lists the packaged skills, ontology and prompts (`CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R001`).
- **FR-002**: The index tool returns changed files only for a previous state (`CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R002`).
- **FR-003**: The hydrate tool indexes a revision through the SDK transport (`CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R003`).
- **FR-004**: Code reads prefer the graph and fall back to a local clone only for an absent repository (`CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R004`).
- **FR-005**: The packaged ontology extends only the core ontology and redeclares no core term (`CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R006`).
- **FR-006**: Every served tool declares its effect, and every change beyond an ordinary write is confirmed (`CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020`).
- **FR-007**: The served tools work on the loaded workspace manifest (`CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R021`).
- **FR-008**: The free Git command is bounded, and typed actions replace it (`CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R022`, `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R023`).
- **FR-009**: Every served tool can succeed (`CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R024`).

## Success Criteria

- **SC-001**: A fresh server lists every packaged skill and ontology resource with no configuration (`CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R001`).
- **SC-002**: A second index call with unchanged files returns no pages (`CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R002`).
- **SC-003**: No served tool sends, overwrites or removes anything without confirmation (`CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020`).

## Edge Cases

- The package ships no prompt file: the prompt listing is empty and the test asserts only files that exist.
- A ref resolves to a revision whose tree is empty: the receipt reports zero batches.
- The engine is unreachable during a read: the tool reports the failure and does not fall back silently to a stale clone.

## Assumptions

- The SDK default content registration and the connector identity entry point stay as declared by `SCION-CONNECTOR-CONTROL-R071` and `SCION-CONNECTOR-CONTROL-R073`.
- The caller supplies the engine client; the connector never holds engine credentials.

## Cross-connector use cases

The connector's classes roll up to core classes, so the questions below join its records with those of other connectors. The pack ships no SHACL shape; each question names the declared domain and range that bound the data instead.

### CQ-1 Which local worktrees belong to a repository that a Git host connector also records?

- Join keys: the clone URL of the repository (`:cloneUrl`).
- OWL: :GitRepository rdfs:subClassOf core:Repository; :worktreeOf links core:Worktree to :GitRepository.
- SHACL: no shape is shipped; :worktreeOf has the domain core:Worktree and the range :GitRepository.
- UQL: SELECT ?tree ?url WHERE { ?tree a core:Worktree ; :worktreeOf ?repo . ?repo :cloneUrl ?url }.

### CQ-2 Which projects of the fleet failed their last validation, and which repository backs each?

- Join keys: the repository a project belongs to (`:projectOfRepository`).
- OWL: :Project rdfs:subClassOf core:SoftwareProject; :projectOfRepository links :Project to :GitRepository.
- SHACL: no shape is shipped; :validationStatus has the domain :Project and the range xsd:string.
- UQL: SELECT ?project ?repo WHERE { ?project a :Project ; :validationStatus "failed" ; :projectOfRepository ?repo }.

### CQ-3 Which person has unfinished work in a repository that another connector assigns to them?

- Join keys: the person's identity in the core class core:Person.
- OWL: :authoredBy has the range core:Person; :GitRepository rdfs:subClassOf core:Repository.
- SHACL: no shape is shipped; :dirty has the range xsd:boolean and :authoredBy the range core:Person.
- UQL: SELECT ?person ?tree WHERE { ?tree a core:Worktree ; :authoredBy ?person ; :dirty true }.

## Overlap check

Searched the specs of this repository for the effect, hint, confirmation and workspace manifest of served tools. `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R005` holds the declaration and guard and is extended; `RM-GOVERNANCE-R029` and `RM-GOVERNANCE-R003` govern when a cleanup may delete and stay as they are. No other row owns the effect of a served tool. A second search for `git_action`, the command line and the unavailable providers found no row either, so `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R022` to `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R024` are new.
