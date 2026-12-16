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

## Requirements

- **FR-001**: The server lists the packaged skills, ontology and prompts (`CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R001`).
- **FR-002**: The index tool returns changed files only for a previous state (`CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R002`).
- **FR-003**: The hydrate tool indexes a revision through the SDK transport (`CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R003`).
- **FR-004**: Code reads prefer the graph and fall back to a local clone only for an absent repository (`CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R004`).
- **FR-005**: The packaged ontology extends only the core ontology and redeclares no core term (`CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R006`).

## Success Criteria

- **SC-001**: A fresh server lists every packaged skill and ontology resource with no configuration (`CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R001`).
- **SC-002**: A second index call with unchanged files returns no pages (`CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R002`).

## Edge Cases

- The package ships no prompt file: the prompt listing is empty and the test asserts only files that exist.
- A ref resolves to a revision whose tree is empty: the receipt reports zero batches.
- The engine is unreachable during a read: the tool reports the failure and does not fall back silently to a stale clone.

## Assumptions

- The SDK default content registration and the connector identity entry point stay as declared by `SCION-CONNECTOR-CONTROL-R071` and `SCION-CONNECTOR-CONTROL-R073`.
- The caller supplies the engine client; the connector never holds engine credentials.

## Cross-connector use cases

The onboarding video family follows the fleet's shared video pattern: every connector commits its own narration source and digest record, the explainer-video production skill renders it offline, and the hosting rule owned in pipelines publishes it as a release asset. The competency questions below answer the family's own surface; no cross-connector join enters the source.

### CQ-1 What does the connector video state?

- Join keys: none — the narration source joins no ontology classes; the scene content digest is the family's only identity.
- OWL: none — the family declares no properties and enters no vocabulary; the words are prose, not triples.
- SHACL: none — no shapes are declared; the bound test holds the JSON shape and the sentence ceilings instead.
- UQL: none — no graph queries exist; the surface is the README embed and the release asset.
- Source: `docs/video/script.json` — one sentence per beat; every sentence echoes a beat of this repository's README and the bound test proves the grounding.

### CQ-2 Where does the video publish and who hosts it?

- Join keys: none — publication joins no classes; the release asset URL is the stable identity.
- OWL: none — the hosting rule declares no ontology; it is a publication policy.
- SHACL: none — the release procedure gates the assets, not a graph; the bound test holds the embed vectors.
- UQL: none — no graph queries exist; consumers read the README link.
- Hosting rule: pipelines' video hosting rule (cited in prose above) — the video publishes as a release asset of the dedicated immutable `video-<version>` release; the Pages deploy carries zero video bytes.

### CQ-3 When does the video re-render?

- Join keys: none — the re-render rule keys on the scene content digest alone.
- OWL: none — the digest is a hash of the committed JSON, not an ontology record.
- SHACL: none — the digest check in the bound test is the only shape the record holds.
- UQL: none — no graph queries exist; the suite reads the record directly.
- Digest: the scene content digest recorded in `docs/video/digest.json` is the SHA-256 of the canonical JSON of the two scene sources, hashed in name order.

Cross-repo ID: PIPE-PAGES-R071 (pipelines' video hosting rule — the release-asset publication of CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R008; it resolves against pipelines' main when its hosting PR merges).
