# RM-WORKSPACE-HOST — Data model

Every closed record carries `schema_version` (integer, starting at 1). A reader refuses a higher version than it knows. Field types use JSON names.

## Entities

| Entity | Fields | Storage |
|---|---|---|
| `Workspace` | `id` (string, 26 characters), `tenant`, `repository`, `branch`, `revision` (string or null), `provider` (`host` or `graph`), `location` (`local`, `remote`, `container`, `cloud`), `principal`, `ref_origin` (`repository` or `foreign`), `state`, `trust` (`Untrusted` or `Trusted`, derived on read from the `trust` table and never stored in this table), `environment` (`source`, `status`, `versions`), `secret_refs` (list of `name`, `scheme`), `denied` (list of paths), `rev`, `updated_at` | SQLite table `workspace`, one row per workspace, body as JSON |
| `FileEntry` | `name`, `kind` (`file`, `dir`, `symlink`, `unknown`), `size`, `mtime_ns`, `rev`, `secret_hint`, `link_target` | Not stored; read from the file system |
| `FileRead` | `path`, `offset`, `length`, `content` (`x-secret-bearing`), `encoding` (`utf-8` or `base64`), `binary`, `rev`, `next_offset` | Not stored |
| `FileWriteResult` | `path`, `rev`, `size` | Not stored; idempotency table holds it 600 s |
| `TrustRecord` | `principal`, `repository`, `location`, `workspace_id` (empty for the branches of the repository itself), `state`, `host_id`, `rev` | SQLite table `trust`, key (`principal`, `repository`, `location`, `workspace_id`) |
| `Share` | `workspace_id`, `principal`, `access` (`read` or `write`) | SQLite table `share`, key (`workspace_id`, `principal`) |
| `AuditEvent` | `id`, `seq`, `ts`, `kind`, `workspace_id`, `tenant`, `principal`, `outcome`, `exit_code` | Append-only file `audit/<tenant>.jsonl`, mode 0600 |
| `SearchMatch` | `path`, `line`, `column`, `text` (`x-secret-bearing`) | Not stored |
| `WatchEvent` | `seq`, `kind` (`created`, `modified`, `deleted`, `overflow`, `rescan`), `path`, `digest` | Not stored; the SDK replay ring holds it |
| `IdempotencyEntry` | `key`, `op`, `params_digest`, `result`, `expires_at` | SQLite table `idempotency`, 600 s |

`AuditEvent.kind` is one of `workspace.open`, `workspace.close`, `trust.change`, `share.change`, `terminal.open`, `terminal.close`, `task.run` and `port.forward`. The stored `Workspace` body also holds `root`, `checkout_id`, `fence_token`, and the secret reference targets (`name` to reference). None appears in a served record or a fact. The served record carries the opening `principal`, an identity name that holds no credential.

## State machine: workspace

| From | Event | To |
|---|---|---|
| Absent | Open | Provisioning |
| Provisioning | Provisioned | Ready |
| Provisioning | ProvisionFailed | Failed |
| Provisioning | Stop | Stopped |
| Ready | Suspend | Suspended |
| Suspended | Resume | Ready |
| Suspended | ResumeFailed | Failed |
| Ready | Fail | Failed |
| Failed | Retry | Provisioning |
| Ready | Stop | Stopped |
| Suspended | Stop | Stopped |
| Failed | Stop | Stopped |

Initial: Absent.
Terminal: Stopped.
Refusal: `WORKSPACE_STATE_ILLEGAL` (the transition function raises it and the record stays unchanged).
Illegal pairs: Absent+Provisioned, Absent+ProvisionFailed, Absent+Suspend, Absent+Resume, Absent+ResumeFailed, Absent+Fail, Absent+Retry, Absent+Stop, Provisioning+Open, Provisioning+Suspend, Provisioning+Resume, Provisioning+ResumeFailed, Provisioning+Fail, Provisioning+Retry, Ready+Open, Ready+Provisioned, Ready+ProvisionFailed, Ready+Resume, Ready+ResumeFailed, Ready+Retry, Suspended+Open, Suspended+Provisioned, Suspended+ProvisionFailed, Suspended+Suspend, Suspended+Fail, Suspended+Retry, Failed+Open, Failed+Provisioned, Failed+ProvisionFailed, Failed+Suspend, Failed+Resume, Failed+ResumeFailed, Failed+Fail, Stopped+Open, Stopped+Provisioned, Stopped+ProvisionFailed, Stopped+Suspend, Stopped+Resume, Stopped+ResumeFailed, Stopped+Fail, Stopped+Retry, Stopped+Stop.

## State machine: trust

| From | Event | To |
|---|---|---|
| Untrusted | Grant | Trusted |
| Trusted | Revoke | Untrusted |
| Trusted | HostChanged | Untrusted |

Initial: Untrusted (a missing record reads Untrusted).
Terminal: none (Trusted and Untrusted alternate).
Refusal: `WORKSPACE_TRUST_STATE_ILLEGAL` (a Grant on a Trusted record, a Revoke or a HostChanged on an Untrusted record).
Illegal pairs: Untrusted+Revoke, Untrusted+HostChanged, Trusted+Grant.
