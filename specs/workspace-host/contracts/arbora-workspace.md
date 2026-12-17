# Workspace operations seam

Provider: repository-manager RM-WORKSPACE-HOST-R002.1
Provider: repository-manager RM-WORKSPACE-HOST-R002.2
Provider: repository-manager RM-WORKSPACE-HOST-R005.3
Provider: repository-manager RM-WORKSPACE-HOST-R005.4
Provider: repository-manager RM-WORKSPACE-HOST-R005.6
Provider: repository-manager RM-WORKSPACE-HOST-R001.2
Provider: repository-manager RM-WORKSPACE-HOST-R009.1
Consumer: arbora ARBORA-OPS-R996.1
Consumer: arbora ARBORA-OPS-R996.3
Consumer: arbora ARBORA-OPS-R996.4
Consumer: arbora ARBORA-OPS-R996.9

The door serves the `workspace.*` operations. It routes each to the connector tool of the same name with dots turned into underscores. The host answers for one tenant at one location. The door serves `workspace.channel.open` itself. Arbora never dials into a client machine: a `local` host on a desktop registers through a reverse tunnel of the existing tunnel connector or through the desktop's own door.

## Wire shape

The door calls MCP tools with the acting user forwarded. Each tool takes `workspace_id` and its own fields, and returns one closed record with `schema_version`.

| Operation | Tool | Request fields | Response record |
|---|---|---|---|
| `workspace.files.list` | `workspace_files_list` | `workspace_id`, `path`, `cursor` | page of `FileEntry` (at most 1000) and `next_cursor` |
| `workspace.files.read` | `workspace_files_read` | `workspace_id`, `path`, `offset`, `length` | `FileRead` |
| `workspace.files.write` | `workspace_files_write` | `workspace_id`, `path`, `content`, `if_match`, `idempotency_key` | `FileWriteResult` |
| `workspace.trust.get` and `workspace.trust.set` | `workspace_trust_get`, `workspace_trust_set` | `workspace_id`, `event` | `TrustRecord` |
| `workspace.files.stat`, `.create`, `.delete`, `.rename` | `workspace_files_stat`, `workspace_files_create`, `workspace_files_delete`, `workspace_files_rename` | `workspace_id`, `path` and the call fields | `FileEntry` or the removed paths |
| `workspace.search.text` | `workspace_search_text` | `workspace_id`, `pattern`, options | ordered batches and a totals record |
| `workspace.vcs.*` credentials | `workspace_checkout_ref` | `workspace_id` | `{checkout_id, fence_token}` for the door only; `x-secret-bearing` |
| `workspace.packs.admit` | `workspace_packs_load` | `workspace_id`, `pack`, `version`, `digest`, bytes | the stored digest |
| audit pull | `workspace_audit_list` | `cursor` | page of `AuditEvent` (at most 500) and `next_cursor` |

Every tool declares its scope in its metadata (`workspace:read`, `workspace:write` or `workspace:exec`) and requires an acting user. The door writes the audit events into its identity audit chain. A call from another tenant answers `WORKSPACE_NOT_FOUND`.

## Refusal codes

`WORKSPACE_NOT_FOUND` (unknown id or another tenant), `WORKSPACE_STATE_ILLEGAL`, `WORKSPACE_FORBIDDEN` (no acting user), `PATH_ESCAPE`, `FILE_NOT_FOUND`, `FILE_CONFLICT`, `FILE_TOO_LARGE`, `PACK_NOT_ADMITTED`. The door passes each code through unchanged.

## Authoritative types

`packages/workspace-host/glebe_connector/models.py` in this repository holds the closed records (planned). The door holds the typed registry entries in `arbora/api/ops/workspace.py` (planned).

## Test vectors

`tests/vectors/workspace_files.json` (planned) holds one request and one response for each tool and one for each refusal. Both repositories test against the same file.
