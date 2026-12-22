# Seam: workspace checkouts and version control for the IDE

Governing spec: [spec.md](../spec.md).

Provider: repository-manager RM-GOVERNANCE-R040
Provider: repository-manager RM-GOVERNANCE-R040.1
Provider: repository-manager RM-GOVERNANCE-R040.2
Provider: repository-manager RM-GOVERNANCE-R040.3
Provider: repository-manager RM-GOVERNANCE-R041.1
Provider: repository-manager RM-GOVERNANCE-R041.2
Provider: scion-sdk SCION-CONNECTOR-CONTROL-R946
Provider: scion-sdk SCION-CONNECTOR-CONTROL-R947
Consumer: repository-manager RM-GOVERNANCE-R040.2
Consumer: repository-manager RM-WORKSPACE-HOST-R001.2
Consumer: repository-manager RM-WORKSPACE-HOST-R001.6
Consumer: arbora ARBORA-OPS-R946.1
Consumer: arbora ARBORA-OPS-R946.11
Consumer: arbora ARBORA-OPS-R946.12

The workspace host is the separate distribution `glebe-connector` of this repository (`packages/workspace-host/`, `RM-WORKSPACE-HOST`). It never runs `git worktree` itself and imports nothing from `repository_manager` (`RM-WORKSPACE-HOST-R010.1`). It calls the `rm_workspace_checkout_*` tools, and that checkout lease is its only seam to the manager. Arbora serves the `workspace.vcs.*` operations and calls the `rm_workspace_vcs_*` tools through the fleet call path, with the ids that the host gives only to the door.

## Wire shape

| Tool | Request | Answer |
|---|---|---|
| `rm_workspace_checkout_allocate` | `{tenant, principal, repository, branch, base, location, lease_ttl_s, idempotency_key}` | `{checkout_id, path, branch, fence_token, lease_expires_at, ref_origin, checkout}` |
| `rm_workspace_checkout_heartbeat` | `{checkout_id, fence_token}` (an optional `tenant` makes a foreign checkout not found) | `{lease_expires_at}` |
| `rm_workspace_checkout_release` | `{checkout_id, fence_token}` | `{removed, recovery_anchor?}` |
| `rm_workspace_vcs_status` | `{checkout_id, fence_token}` | files with hunks `{id, header, lines}`, and `conflicts` |
| `rm_workspace_vcs_stage_hunks`, `rm_workspace_vcs_unstage_hunks` | `{checkout_id, fence_token, hunk_ids}` or `{checkout_id, fence_token, paths}` | the updated status |
| `rm_workspace_vcs_commit` | `{checkout_id, fence_token, paths, message}` | `{commit, tree, gate_identity}` |
| `rm_workspace_vcs_branch`, `rm_workspace_vcs_switch` | `{checkout_id, fence_token, name}` | the branch |
| `rm_workspace_vcs_push` | `{checkout_id, fence_token, name, changeset_digest}` and the approval reference | the queue candidate id |

`rm_workspace_vcs_status` is a read. The three lease tools, `rm_workspace_vcs_stage_hunks`, `_unstage_hunks`, `_commit`, `_branch` and `_switch` are ordinary writes with the effect `write`: they take no `confirm` and need no approval. `rm_workspace_vcs_push` has the effect `approval_required`. Its caller sends the approval reference in the request metadata under `arbora/approval_ref` and the reviewed digest as `changeset_digest`. A call without the reference changes nothing and answers `APPROVAL_REQUIRED` with the server, the tool and the digest that the approval must name.

`location` is one of `local`, `remote`, `container` and `cloud`. A tool serves only the location kind of its own setting. The fence token never reaches a page, a log or a trace; the answer to the host and the host's reply to the door are the only places it travels, and arbora keeps it server side. `ref_origin` is `repository` or `foreign`; the host reads a missing or unknown value as `foreign`. `rm_workspace_checkout` answers a service principal only. A retry of `allocate` with the same `idempotency_key` returns the same record.

## Lease machine

The lease of a checkout is the lane record of `RM-GOVERNANCE-R041.1`: allocate creates the lane, `heartbeat` is the `Heartbeat` event, `release` is `Finish` or `Abort`, and an expired lease stays live until it is quarantined. A write is admitted only under a live lease (`RM-GOVERNANCE-R041.2`).

## Refusal codes

- `APPROVAL_REQUIRED`: a push has no approval that names this call.
- `WORKSPACE_STATE_ILLEGAL`: the branch is held by another lane, the checkout is dirty for a switch, or a staged path still holds conflict regions.
- `WORKSPACE_FORBIDDEN`: the principal or fence token does not match the lane, or the caller of `rm_workspace_checkout` is not a service principal.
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
