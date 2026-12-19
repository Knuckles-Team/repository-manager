# RM-CONNECTOR — Implementation plan

Governing spec: [spec.md](spec.md). Rows: [requirements.md](requirements.md).

## Summary

The migration is done in the code: the tool registrars in `repository_manager/mcp_tools/` and the server in `repository_manager/mcp_server.py` use only public `scion_sdk` modules, and governance is hosted in `repository_manager/governance/`. What remains is proof that stays true: a machine-readable import inventory and a package-wide retired-name scan, both now built and bound. Reuse candidates found by searching the code first: `scripts/check_import_safety.py` (an `ast` walk over the package), `tests/governance/test_no_parallel_lane_authority.py` (the retired-import scan) and `tests/test_adapter_extraction.py` (the tool catalog golden). Do not add a local copy of SDK types or governance helpers.

```text
repository-manager-mcp   pyproject.toml:53
  -> mcp_server           repository_manager/mcp_server.py:1002
  -> get_mcp_instance     mcp_server.py:973
  -> create_mcp_server / register_tool_surface   scion_sdk.mcp
  -> mcp_tools/*.py registrars -> LaneRegistry, WorktreeManager, merge_queue, governance concept_allocator
```

## Technical Context

- **Language/Version**: Python 3.14 standard, floor 3.12 (`requires-python >=3.12,<3.15`).
- **Primary Dependencies**: `scion-sdk[mcp]` (`pyproject.toml:12`), fastmcp, pydantic.
- **Storage**: N/A.
- **Testing**: `pytest` with fake MCP and SDK clients and temporary Git repositories.
- **Target Platform**: Linux, macOS and Windows.
- **Project Type**: Connector.
- **Performance Goals**: N/A.
- **Constraints**: keep public action schemas stable or version them; preserve typed failure codes and reject absent credentials before effects; start with only declared dependencies installed; log capability names and error classes, never credentials or private paths.
- **Scale/Scope**: 6 rows, 2 user stories, 5 `FR-` labels and 2 `SC-` labels.

## Constitution Check

- **I. Single owner and reusable architecture**: pass. SDK for transport, this repository for governance, no local copies.
- **II. Complete specification before construction**: pass. Each row names its caller chain, shape and test; the two formerly planned checks are built and bound.
- **III. Observable integration and evidence**: pass. Tests start the real server and scan real modules.
- **IV. Quality and release discipline**: pass. Gates are listed under Build contract.
- **V. Amendment and status**: pass. Status is computed by the generator.

## Project Structure

```text
repository_manager/mcp_server.py                    existing: get_mcp_instance
repository_manager/mcp_tools/                       existing: tool registrars over scion_sdk.mcp
repository_manager/governance/                      existing: governance authority
scripts/check_import_safety.py                      existing: ast import walk
scripts/check_import_inventory.py                   existing: import inventory gate
scripts/import_inventory.json                       existing: one record per import
tests/governance/test_no_parallel_lane_authority.py existing: retired-import scan
tests/test_adapter_extraction.py                    existing: catalog golden
tests/test_connector_sdk_boundary.py                 existing: boundary proof
tests/test_import_inventory.py                      existing: inventory bound tests
tests/test_retired_names.py                         existing: retired-name scan
```

## Phase 0: Research

No unknowns that block planning; no `research.md`. The class names and file location of the import inventory are accepted as `RM-CONNECTOR-R002` names them.

## Phase 1: Design

1. **Dependency order.** Governance first (`RM-GOVERNANCE-R001`), connector transport second, orchestration last. At each cut, run package import and the tool catalog golden.
2. **Inventory.** One record per import with module, symbol, caller and class; a dynamic import with a non-literal name is a failure.
3. **Direction.** Reject an import cycle from repository-manager through orchestration back to repository-manager with a dependency-direction test.
4. **Compatibility.** Keep public action schemas stable or version them and publish a migration note in this repository; delete a compatibility path when no caller remains.
5. **Isolation.** Test startup with only declared dependencies installed; a private sibling checkout must not mask missing package metadata.

Data entities: none beyond the inventory records.

Design items:

- **Owner:** `repository-manager`. The connector boundary is this package's MCP server (`repository_manager/mcp_server.py`) and the tool registrars in `repository_manager/mcp_tools/`; transport and dispatch types come from the public `scion_sdk.mcp` API.
- **Cohesion:** one boundary family — the registrars and the server — with governance kept in `repository_manager/governance/` and no local copies of SDK types or governance helpers.
- **Dependency direction:** repository-manager reaches connector transport only through the public scion-sdk API (`scion-sdk[mcp]`, `pyproject.toml:12`); the import inventory classifies every orchestration-package import and a dependency-direction test rejects a cycle back through the orchestration package.
- **Interface depth:** none — the public MCP action names and CLI verbs are the stable contract, held by the tool-catalog golden (`BASELINE_CATALOG_SHA256` in `tests/test_adapter_extraction.py`) and the tool-schema fingerprints; the boundary adds no layer of its own.
- **Special cases:** a dynamic import with a non-literal name is an inventory failure, not a class; absent credentials are refused before any effect; startup is tested with only declared dependencies installed so a private sibling checkout cannot mask missing package metadata.
- **State:** none owned by the boundary itself; the durable state lives in the governance lane and queue records the tools call, and the artifact is the machine-readable import inventory (`scripts/import_inventory.json`).
- **Environment:** Linux, macOS and Windows; Python 3.12–3.14; fastmcp and pydantic as resolved from `uv.lock`.

## Phase 2: Task approach

`tasks.md` holds one task per row in dependency order: governance, transport, the first connector row, the inventory, the contract golden and the removal scan.

## Complexity Tracking

none

## Build contract

- `uv run pytest tests/test_mcp_registration.py tests/test_adapter_extraction.py tests/governance/test_no_parallel_lane_authority.py` passes; the repository `pytest` hook runs `tests` with `-m "not slow and not integration and not native"`.
- The `complexity-staged` hook (`scripts/check_complexity_staged.py`) finds no new function over cyclomatic 10 or cognitive 15, and none regressed.
- `ruff-check`, `ruff-format`, `mypy`, `bandit`, `vulture` and `check-import-safety` pass without a suppression.
- jscpd and dupehound are not configured repository hooks; report the tool gap.
- Spec rows pass `spec-standard`, `plan-conformance` and `spec-decomposition` with zero findings.

## Production caller chain

`repository-manager-mcp` (`pyproject.toml:53`), `mcp_server` (`repository_manager/mcp_server.py:1002`), `get_mcp_instance` (:973), `create_mcp_server` (:977) and `register_tool_surface` (:988) from `scion_sdk.mcp`, then `register_split_action_tools` over `MCP_TOOL_REGISTRY` (:994), whose registrars call the governance, worktree, queue and reservation services. Effects: Git worktrees and refs, lane and queue records. Obsolete paths to delete: none remain; the retired governance module is imported by no production module.

## Cross-repo seams

none. The connector transport is the public `scion_sdk` API; the owner row of that surface in the SDK repository is an owner decision and is cited here once defined.
