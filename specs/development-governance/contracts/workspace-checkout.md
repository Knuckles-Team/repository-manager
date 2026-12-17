# Seam: workspace checkouts and version control for the IDE

Governing spec: [spec.md](../spec.md).

Provider: repository-manager RM-GOVERNANCE-R040
Provider: repository-manager RM-GOVERNANCE-R040.1
Provider: repository-manager RM-GOVERNANCE-R040.2
Provider: repository-manager RM-GOVERNANCE-R040.3
Provider: repository-manager RM-GOVERNANCE-R040.4
Consumer: repository-manager RM-WORKSPACE-HOST-R001.2
Consumer: arbora ARBORA-OPS-R996.1

The workspace host is the separate distribution `glebe-connector` of this repository (`packages/workspace-host/`, `RM-WORKSPACE-HOST`). It never runs `git worktree` itself and imports nothing from `repository_manager` (`RM-WORKSPACE-HOST-R010.1`). It calls `rm_workspace_checkout` as a tool, and that checkout lease is its only seam to the manager. Arbora serves the `workspace.vcs.*` operations and calls `rm_workspace_vcs` through the fleet call path, with the ids that the host gives only to the door.

## Wire shape

| Tool and action | Request | Answer |
|---|---|---|
| `rm_workspace_checkout` `allocate` | `{tenant, principal, repository, branch, base, location, lease_ttl_s, idempotency_key}` | `{checkout_id, path, branch, fence_token, lease_expires_at, checkout}` |
| `rm_workspace_checkout` `heartbeat` | `{checkout_id, fence_token}` (an optional `tenant` makes a foreign checkout not found) | `{lease_expires_at}` |
| `rm_workspace_checkout` `release` | `{checkout_id, fence_token}` | `{removed, recovery_anchor?}` |
| `rm_workspace_vcs` `status` | `{checkout_id, fence_token}` | files with hunks `{id, header, lines}`, and `conflicts` |
| `rm_workspace_vcs` `stage_hunks`, `unstage_hunks` | `{checkout_id, fence_token, hunk_ids}` or `{checkout_id, fence_token, paths}` | the updated status |
| `rm_workspace_vcs` `commit` | `{checkout_id, fence_token, paths, message}` | `{commit, tree, gate_identity}` |
| `rm_workspace_vcs` `branch`, `switch`, `push` | `{checkout_id, fence_token, name}` | the new branch, or the queue candidate id |

`location` is one of `local`, `remote`, `container` and `cloud`. A tool serves only the location kind of its own setting. The fence token never reaches a page, a log or a trace; the answer to the host and the host's reply to the door are the only places it travels, and arbora keeps it server side. A retry of `allocate` with the same `idempotency_key` returns the same record.

## Lease machine

The lease of a checkout is one explicit state machine (`RM-GOVERNANCE-R040.4`). The states are `Absent` (initial), `Leased`, `Retained`, `Expired` and `Released`; `Expired` and `Released` are terminal. The events are `Allocate`, `Heartbeat`, `ReleaseClean`, `ReleaseDirty` and `Expire`. `Allocate` leases an absent checkout; `Heartbeat` keeps a leased one and resumes a retained one; `ReleaseClean` ends a leased or retained lease released and removes the checkout; `ReleaseDirty` retains a checkout with work at risk and names its recovery anchor; `Expire` fires when the deadline of a leased or retained lease passes. The state is stored, and any other pair refuses `WORKSPACE_STATE_ILLEGAL`. The ontology declares it as `CheckoutLeaseMachine`.

## Refusal codes

- `WORKSPACE_STATE_ILLEGAL`: the branch is held by another lane, the checkout is dirty for a switch, or a staged path still holds conflict regions.
- `WORKSPACE_FORBIDDEN`: the principal or fence token does not match the lane.
- `LANE_QUOTA_EXCEEDED`: a count or disk quota refuses the allocation.
- `PATH_ESCAPE`: the checkout path leaves the tenant root.
- `WORKSPACE_NOT_FOUND`: the checkout id is unknown or belongs to another tenant.
- `HUNK_STALE`: a hunk id is in neither the staged nor the unstaged diff.
- `WORKSPACE_LOCATION_UNREACHABLE`: the location is not this host.
- `INVALID_ARGUMENT`: a lease time, a key length or a required field is out of range.
- `VCS_GATES_FAILED`: the declared gate is red, and nothing is committed.
- `PATH_NOT_REVIEWED`: the index holds a path outside the reviewed list.

## Authoritative types

- `LaneRecord` and the typed lane errors in `repository_manager/lane_record.py` and `repository_manager/lane_registry.py`.
- `packages/workspace-host/glebe_connector/checkout.py::CheckoutPort` is the host side of `rm_workspace_checkout`; the wire fields are the ones of this contract, the fence token is a bearer credential and logs carry the first 8 hex characters of its SHA-256 only (`RM-WORKSPACE-HOST-R001.2`).
- The commit result of `safe_commit` in `repository_manager/safe_commit.py`.

## Test vectors

- `tests/test_workspace_checkout.py::test_allocate_conflict_stale_fence_and_release_containment` holds the checkout vector.
- `tests/test_workspace_vcs.py::test_stage_hunk_commit_reviewed_paths_and_queue_push` holds the version control vector.
