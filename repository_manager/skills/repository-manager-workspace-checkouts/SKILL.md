---
name: repository-manager-workspace-checkouts
skill_type: skill
description: >-
  Lease, keep alive and release the isolated checkout of a workspace host with the rm_workspace_checkout tool, and stage hunks, commit reviewed paths and promote a branch through the merge queue with the rm_workspace_vcs tool. Do NOT use for ordinary lanes (repository-manager-lane-lifecycle) or for reading source as changesets (repository-manager-source-changesets).
license: MIT
tags: [repository-manager, workspace, checkout, lease, hunks, commit, merge-queue, mcp]
metadata:
  author: Knuckles-Team
  version: '1.0.0'
---
# Repository Manager — Workspace Checkouts and Version Control

Scope: a workspace host asks the manager for one isolated checkout per repository branch. The manager leases it through the lane registry, so the branch has one holder, a quota and a fence token. The version control tool stages, commits and promotes in that checkout through the same gated path every lane uses. The tools add no second lane authority, commit path or queue.

## When to use
- Open a workspace: allocate a checkout for a tenant, a principal, a repository and a branch.
- Keep the lease alive with a heartbeat, and release it when the work ends.
- Read the hunks of a checkout, stage or unstage single hunks or whole paths, commit the reviewed paths, create or switch a branch, and offer the branch to the merge queue.

## When NOT to use
- Lanes for agents on the host itself: `repository-manager-lane-lifecycle`.
- Reading or committing engine-held changesets: `repository-manager-source-changesets`.

## Tools
| Tool | Effect | Key parameters |
|---|---|---|
| `rm_workspace_checkout` `allocate` | write | `tenant`, `principal`, `repository`, `branch`, `base`, `location`, `lease_ttl_s`, `idempotency_key` |
| `rm_workspace_checkout` `heartbeat` | write | `checkout_id`, `fence_token` |
| `rm_workspace_checkout` `release` | write | `checkout_id`, `fence_token` |
| `rm_workspace_vcs` `status` | read | `checkout_id`, `fence_token` |
| `rm_workspace_vcs` `stage_hunks`, `unstage_hunks` | write | `checkout_id`, `fence_token`, `hunk_ids` or `paths` |
| `rm_workspace_vcs` `commit` | write | `checkout_id`, `fence_token`, `paths`, `message` |
| `rm_workspace_vcs` `branch`, `switch`, `push` | write | `checkout_id`, `fence_token`, `name` |

The served tool names are one per action: `rm_workspace_checkout_allocate`, `rm_workspace_checkout_heartbeat`, `rm_workspace_checkout_release`, `rm_workspace_vcs_status`, `rm_workspace_vcs_stage_hunks`, `rm_workspace_vcs_unstage_hunks`, `rm_workspace_vcs_commit`, `rm_workspace_vcs_branch`, `rm_workspace_vcs_switch` and `rm_workspace_vcs_push`.

## Procedure
1. Allocate with an `idempotency_key`. A repeat with the same key returns the same checkout. Keep the `fence_token`: it is a bearer credential. Never print or store it, and log at most the first 8 hex characters of its SHA-256.
2. Heartbeat before `lease_expires_at`. A lease that is not renewed expires and frees the branch for reclaim; it removes no file.
3. Read `status`. A hunk id does not change when other hunks are staged. Stage the hunks to commit; a hunk that is already staged changes nothing.
4. `commit` and `push` are approved writes. Read `changeset_digest` (for `commit`) or `head_digest` (for `push`) from `status`, get an approval proof bound to that call from the owner, and pass both as `approval_ref` and `changeset_digest`. The proof is spent once; a digest that differs from the content now at hand refuses `GIT_WRITE_DIGEST_MISMATCH` and writes nothing. Commit only the reviewed `paths`. The commit runs the declared gate; a red gate commits nothing.
5. `push` offers the branch to the merge queue and returns the candidate id. The queue promotes it. Nothing here runs `git push`.
6. Release when the work ends. A clean checkout whose commits are all in the base is removed with its own directory only. Any other checkout stays and returns its recovery anchor.

## Refusals
- `WORKSPACE_STATE_ILLEGAL`: another lane holds the branch, the lease is not live (any write action on a lane that is not Active or whose expiry has passed refuses), a switch finds a dirty checkout, or a staged path still holds conflict regions.
- `GIT_WRITE_NOT_APPROVED`: no proof, a proof for another call or caller, or one already spent.
- `GIT_WRITE_DIGEST_MISMATCH`: the digest is missing or differs from the content to write.
- `WORKSPACE_FORBIDDEN`: the principal or fence token does not match the lane.
- `WORKSPACE_NOT_FOUND`: the checkout id is unknown or belongs to another tenant.
- `LANE_QUOTA_EXCEEDED`: a count or disk quota refuses the allocation.
- `PATH_ESCAPE`: the checkout path would leave the tenant root.
- `WORKSPACE_LOCATION_UNREACHABLE`: the manager serves another location kind.
- `HUNK_STALE`: a hunk id is in neither diff.
- `VCS_GATES_FAILED`: the declared gate is red.
- `PATH_NOT_REVIEWED`: the index holds a path outside the reviewed list.

## Settings
`WORKSPACE_LOCATION_KIND` names the one location kind this manager serves (`local`, `remote`, `container` or `cloud`; default `local`). `WORKSPACE_TENANT_ROOT` is the directory that holds one subdirectory of checkouts per tenant.
