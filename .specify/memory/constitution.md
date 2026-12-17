# repository-manager constitution

Status: RATIFIED. Drafted: 2026-09-28. Ratified: 2026-11-05. Version: 0.2.0. Amended: 2026-12-17 (adds Article VI, the workspace host). Specification index: [specs/README.md](../../specs/README.md).

## I. Single owner and reusable architecture

This repository owns repository discovery, source control, worktrees, and governed execution. A design must inventory existing public components and callers before adding code, name one legal owner, preserve dependency direction, and reuse the existing live wiring. Cross-repository capabilities cite the owner spec by stable ID; no second authority or dormant parallel implementation is accepted.

## II. Complete specification before construction

A contribution records behavior and acceptance in `spec.md`, architecture/data/security/failure design in `plan.md`, exact positive and negative proof in `test-spec.md`, and sequenced work in `tasks.md`. Unresolved choices are explicit. The checked-in spec, not a local plan draft or generated report, is the contributor-facing build contract.

## III. Observable integration and evidence

Acceptance follows a real entrypoint through the intended owner and effect boundary. Tests cover refusal, authorization, idempotency and recovery where applicable. Evidence names the exact revision, command, environment and result; source-only success never claims served or release acceptance.

## IV. Quality and release discipline

Apply this repository's CCCC, jscpd, dupehound, KISS, language-native, contract, package and release gates as relevant. Fix real complexity and duplication at the owner; do not suppress findings or split logic merely to satisfy a scanner. Update public docs and delete superseded paths after consumers move.

## V. Amendment and status

Amend this constitution in a reviewed change that states the reason and impact. Mark a spec `LANDED` only when its source is merged at an exact owning-repository revision. Mark it `ACCEPTED` only after the required consumer, runtime, quality and release receipts meet the checked-in spec's acceptance gates. Record both states separately.

## VI. The workspace host is its own distribution and process

`packages/workspace-host/` is a second distribution of this repository (`glebe-connector`, import `glebe_connector`), released with the manager through `[tool.pipelines] release-packages`. It has its own connector identity and process, runs as the tenant's identity at each location, and holds no forge or release credential. The articles below bind the host families `RM-WORKSPACE-HOST` and `RM-WORKSPACE-PROCESSES`; none weakens Articles I to V.

- **WH-I. One connector, no second door.** The host is reached only through Arbora, opens no public listener and imports only the connector SDK, never `repository_manager`. Enforced by `packages/workspace-host/tests/test_boundary.py::the_host_imports_nothing_from_repository_manager` (`RM-WORKSPACE-HOST-R010.1`) and the listener test of `RM-WORKSPACE-PROCESSES-R006.2`. Plan check: does the change open a port Arbora does not front?
- **WH-II. Relay, never interpret.** The host relays language server, debug adapter and terminal bytes and reads none. Enforced by `packages/workspace-host/tests/test_relay.py::relay_is_byte_transparent` (`RM-WORKSPACE-PROCESSES-R002.2`). Plan check: does the change read a relayed message?
- **WH-III. Trust before processes.** No process starts in an untrusted workspace; every start passes one `spawn`. Enforced by `packages/workspace-host/tests/test_trust.py::every_start_checks_trust` (`RM-WORKSPACE-HOST-R005.5`).
- **WH-IV. A secret is a reference, and a forge or release credential never reaches the host.** A secret reaches a process by reference, resolved on the host, never returned, logged or traced; the spawn environment is an allowlist that holds no forge or release credential. Enforced by `packages/workspace-host/tests/test_secrets.py::reference_resolved_on_host_never_returned` (`RM-WORKSPACE-HOST-R005.2`) and `packages/workspace-host/tests/test_boundary.py::the_spawn_environment_is_an_allowlist_without_forge_or_release_credentials` (`RM-WORKSPACE-HOST-R010.2`).
- **WH-V. Every lifecycle is an explicit machine.** Workspace, terminal, task and trust are each one state machine with a transition function and a test per edge. Enforced by the per-machine edge tests of each spec.
- **WH-VI. Tenants never share a process or a mount.** Enforced by `packages/workspace-host/tests/test_tenant_isolation.py::two_tenants_share_nothing` (`RM-WORKSPACE-HOST-R005.4`).
- **WH-VII. Reuse the reference tools.** Environments come from the reference container tool, search from the standard search tool, file events from the operating-system notifier. Enforced by the dependency list check of `RM-WORKSPACE-HOST-R001.3`.
- **WH-VIII. One direction of dependency.** The manager reaches the host only through the channel and tool contract, never by import; the host reaches the manager only through the checkout lease seam of `RM-GOVERNANCE-R040.1`. Enforced by `RM-WORKSPACE-HOST-R010.3`.

Limits of the host: first page of a 100000-entry directory in 300 ms (`RM-WORKSPACE-HOST-R008.1`), first search result over 500000 files in 500 ms (`RM-WORKSPACE-HOST-R008.1`), terminal echo in 30 ms p95 (`RM-WORKSPACE-PROCESSES-R007.1`), at most 8 terminals per workspace (`RM-WORKSPACE-PROCESSES-R001.4`).
