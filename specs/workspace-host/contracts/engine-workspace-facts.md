# Workspace facts seam

Provider: medulla MEDULLA-SDLC-R040.1
Provider: medulla MEDULLA-SDLC-R040.2
Consumer: repository-manager RM-WORKSPACE-HOST-R005.1
Consumer: repository-manager RM-WORKSPACE-HOST-R009.2

The host reports one fact per workspace to the engine through the accepted ingest contract. The host holds the live trust state. The engine keeps the record.

## Wire shape

| Field | Type | Meaning |
|---|---|---|
| `id` | string | Workspace id |
| `repository` | string | Repository name |
| `branch` | string | Branch name |
| `location` | string | `local`, `remote`, `container` or `cloud` |
| `principal` | string | Principal that holds the workspace |
| `state` | string | One of the six workspace states |
| `trust` | string | `Untrusted` or `Trusted` |
| `updated_at` | string | UTC timestamp; display only |
| `rev` | integer | The `Workspace.rev` of the host; it grows by one for each change, and the engine orders facts by it |

A batch holds at most 500 facts; the connector sends each change as its own fact, in `rev` order, and the engine refuses a larger batch with `INGEST_JOB_INVALID`.

The fact holds no path, no file content and no secret reference. The record maps onto the engine `Workspace` kind.

## Refusal codes

`contract_not_accepted` and `undeclared_nested_value` come from the SDK ingest runner and stop the batch. The checkpoint stays unchanged. The host adds no code.

## Authoritative types

The engine `Workspace` kind (`MEDULLA-SDLC-R040.1`). `packages/workspace-host/glebe_connector/facts.py` (planned) builds the record from a nine-field allow-list.

## Test vectors

`tests/vectors/workspace_fact.json` (planned) holds one fact per state and a trust change.
