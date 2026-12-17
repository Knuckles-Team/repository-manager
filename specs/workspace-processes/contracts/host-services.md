# Contract — the host services the process family calls

Seam between the process family and the workspace host family of this repository. The process family starts no process before the host family confirms the workspace is Ready and trusted. It reads the workspace record and never stores a copy.

Provider: repository-manager RM-WORKSPACE-HOST-R001.1
Provider: repository-manager RM-WORKSPACE-HOST-R001.3
Provider: repository-manager RM-WORKSPACE-HOST-R001.4
Provider: repository-manager RM-WORKSPACE-HOST-R002.3
Provider: repository-manager RM-WORKSPACE-HOST-R005.2
Provider: repository-manager RM-WORKSPACE-HOST-R005.3
Provider: repository-manager RM-WORKSPACE-HOST-R005.4
Provider: repository-manager RM-WORKSPACE-HOST-R005.5
Consumer: repository-manager RM-WORKSPACE-PROCESSES-R001.1
Consumer: repository-manager RM-WORKSPACE-PROCESSES-R001.4
Consumer: repository-manager RM-WORKSPACE-PROCESSES-R001.5
Consumer: repository-manager RM-WORKSPACE-PROCESSES-R002.1
Consumer: repository-manager RM-WORKSPACE-PROCESSES-R004.1
Consumer: repository-manager RM-WORKSPACE-PROCESSES-R004.4
Consumer: repository-manager RM-WORKSPACE-PROCESSES-R005.1
Consumer: repository-manager RM-WORKSPACE-PROCESSES-R006.3
Consumer: repository-manager RM-WORKSPACE-PROCESSES-R006.4

## Wire shape

The host family exposes the in-process calls below. Every call takes the host `Services` (settings, stores, port and credential provider) as its first argument, built once at start. A rename keeps the inputs and outputs. `spawn` is the one process start of the host family. The launcher of this family builds a `StartSpec` and calls `spawn`.

| Call | Row | Input | Output |
|---|---|---|---|
| `WorkspaceStore.get` | `RM-WORKSPACE-HOST-R001.1` | `workspace_id`, tenant from the SDK context | The stored record with `state`, `revision`, `root`, `location` and `tenant`, or `WORKSPACE_NOT_FOUND` |
| `trust.require_trusted` | `RM-WORKSPACE-HOST-R005.5` | the workspace record | Nothing, or `WORKSPACE_TRUST_REQUIRED` |
| `environment.resolve` | `RM-WORKSPACE-HOST-R001.3` | the workspace record | A `ResolvedEnvironment` with the variables and the parsed dev container `customizations`, or `ENVIRONMENT_UNRESOLVED` |
| `secrets.resolve_env` | `RM-WORKSPACE-HOST-R005.2` | the workspace record | An opaque `ResolvedEnv` for the child environment only, or `SECRET_REFERENCE_UNRESOLVED`. It is never returned, logged or traced |
| `audit.emit` | `RM-WORKSPACE-HOST-R005.3` | a typed `AuditEvent` | Nothing. The event holds no input bytes and no environment value |
| `confinement.confine` | `RM-WORKSPACE-HOST-R002.3` | the root and a workspace-relative path | A `Resolved` with the descriptor of the parent directory, the final name and the relative path, or `PATH_ESCAPE` |
| `tenancy.process_identity` | `RM-WORKSPACE-HOST-R005.4` | the workspace record | The operating-system identity or container under which a process must start |
| `location.host_location` | `RM-WORKSPACE-HOST-R001.4` | none | `local`, `remote`, `container` or `cloud` |
| `spawn.spawn` | `RM-WORKSPACE-HOST-R005.5` | the workspace record and a `StartSpec` | A `SpawnedProcess` with `pid`, the PTY master descriptor and `kill`, or a refusal of the calls above |

A build host that is down is refused by the door with `WORKSPACE_LOCATION_UNREACHABLE` before a call reaches this family.

## Refusal codes

- `WORKSPACE_NOT_FOUND`: the workspace is absent or belongs to another tenant.
- `WORKSPACE_STATE_ILLEGAL`: the workspace is not Ready.
- `WORKSPACE_TRUST_REQUIRED`: the workspace is Untrusted.
- `ENVIRONMENT_UNRESOLVED`: no environment could be resolved.
- `SECRET_REFERENCE_UNRESOLVED`: a reference has no value on this host.
- `PATH_ESCAPE`: a path leaves the workspace root.
- `WORKSPACE_LOCATION_UNREACHABLE`: the call names another location than this host.

## Authoritative types

The workspace record and the calls of the host family (planned in `packages/workspace-host/glebe_connector/store.py`, `trust.py`, `environment.py`, `secrets.py`, `audit.py`, `confinement.py`, `tenancy.py`, `location.py` and `spawn.py`). `StartSpec` of the launcher (planned in `packages/workspace-host/glebe_connector/processes/launcher.py`).

## Test vectors

`packages/workspace-host/tests/test_trust.py::every_start_checks_trust` and `packages/workspace-host/tests/test_secrets.py::reference_resolved_on_host_never_returned` of the host family, and `packages/workspace-host/tests/test_launcher.py::test_every_start_checks_trust_first_and_only_spawn_forks` of this family.
