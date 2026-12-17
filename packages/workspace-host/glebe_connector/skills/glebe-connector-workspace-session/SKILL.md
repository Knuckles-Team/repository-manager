---
name: glebe-connector-workspace-session
skill_type: skill
description: >-
  Open, inspect and close a developer workspace on the workspace host, and read or change its trust, through the workspace_open, workspace_get, workspace_close, workspace_list, workspace_facts, workspace_capabilities, workspace_checkout_ref, workspace_trust_get and workspace_trust_set tools. Do NOT use for reading or writing files (glebe-connector-workspace-files).
license: MIT
tags: [workspace, trust, checkout, session, mcp]
metadata:
  author: Knuckles-Team
  version: '1.0.0'
---
# Workspace host: session and trust

Scope: one workspace is one leased checkout of a repository branch, served for one tenant at one location. The host holds the lease with the repository manager and keeps it alive until you close the workspace.

## When to use
- Open a workspace for a repository branch, or reuse the one already open.
- List your workspaces and read the state and trust of each.
- Close a workspace when the work ends.
- Read or change whether processes may start in a repository at a location.

## When NOT to use
- Reading or writing files: `glebe-connector-workspace-files`.

## Tools
| Tool | Effect | Key parameters |
|---|---|---|
| `workspace_open` | write | `repository`, `branch`, `idempotency_key`, `base`, `location` |
| `workspace_get` | read | `workspace_id` |
| `workspace_close` | write | `workspace_id` |
| `workspace_list` | read | none |
| `workspace_facts` | read | none; a service principal only |
| `workspace_capabilities` | read | none |
| `workspace_checkout_ref` | read | `workspace_id` |
| `workspace_trust_get` | read | `workspace_id` |
| `workspace_trust_set` | write | `workspace_id`, `event` |

## Procedure
1. Call `workspace_list`. If a workspace of the repository branch is Ready, use it.
2. Otherwise call `workspace_open` with a new `idempotency_key`. The same key and parameters return the same workspace; the same key with other parameters is refused.
3. Read `trust` in the record. A new workspace is Untrusted. Trust lets the repository start processes, so call `workspace_trust_set` with `Grant` only when the requester has said to.
4. Call `workspace_close` when the work ends. A closed workspace releases its checkout and ends its processes.

## Refusals
- `WORKSPACE_FORBIDDEN`: the caller is not an authenticated user.
- `WORKSPACE_NOT_FOUND`: no workspace of this tenant has the identifier.
- `WORKSPACE_STATE_ILLEGAL`: the state forbids the call, for example closing a closed workspace.
- `WORKSPACE_LOCATION_UNREACHABLE`: the repository manager or the location is down. Retry later.
- `WORKSPACE_TRUST_REQUIRED`: a process start needs trust the user has not granted.

## Secrets
The checkout reference holds a lease token. Never print, store or send it. A secret reference names where a value lives; it is never the value.
