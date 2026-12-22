---
name: repository-manager-worktree-orchestration
skill_type: skill
description: >-
  Concurrent multi-session git worktree orchestration via the repository-manager MCP server — create, list, sync, merge, prune, and audit linked worktrees under a shared workspace. Do NOT use for bulk clone/pull/push across repos (repository-manager-bulk-git-operations) or per-project validation/version bumps (repository-manager-workspace-validation).
license: MIT
tags: [repository-manager, git, worktree, workspace, mcp]
metadata:
  author: Knuckles-Team
  version: '0.1.0'
---
# Repository Manager — Worktree Orchestration

Scope: Concurrent multi-session git worktree orchestration via the repository-manager MCP server — create, list, sync, merge, prune, and audit linked worktrees under a shared workspace. Use when the agent must open an isolated branch worktree for a session, list/audit which worktrees are merged / active / stale / dangling, sync a worktree against its base, merge finished work back, or safely prune merged worktrees. Do NOT use for bulk clone/pull/push across repos (repository-manager-bulk-git-operations) or per-project validation/version bumps (repository-manager-workspace-validation).

Manage git **worktrees** for concurrent multi-session development over the
repository-manager MCP server. Each session works a repo in its own worktree on its
own branch under `/home/app/worktrees/<repo>/<branch>` (shared `.git`, no re-clone),
leaving the canonical checkout on its default branch so a working-tree reset never
disturbs in-flight work.

## When to use
- Open an isolated worktree/branch for a new session (`add`, or `bulk_add` across repos).
- List existing worktrees for one repo or the whole workspace (`list`).
- Classify worktrees as merged / active / stale / dangling before pruning (`audit`).
- Bring a worktree up to date with its base (`sync`), or merge finished work back (`merge`).
- Remove a worktree and optionally its branch (`remove`), or prune stale admin pointers (`prune`).

## When NOT to use
- **Running a unit of work as an isolated lane** (isolation exports, the traps, preflight,
  finishing) → `repository-manager-lane-lifecycle`. That is the skill to reach for first;
  this one is the raw verb surface underneath it.
- **Landing a branch, gates, or conflict resolution** → `repository-manager-merge-and-reconcile`.
- **Waves across many repos, mass audits and prunes, concurrency sizing** →
  `repository-manager-fleet-scale-operations`.
- Bulk clone / pull / push / commit across repositories → `repository-manager-bulk-git-operations`.
- Install / build / validate / version-bump managed projects → `repository-manager-workspace-validation`.
- Editing files inside a worktree — that is ordinary file work, not this tool.

## Prerequisites & environment
Connect via the `mcp-client` skill against the **`repository-manager`** MCP server.

| Variable | Required | Notes |
|----------|----------|-------|
| `REPOSITORY_MANAGER_WORKSPACE` / `WORKSPACE_PATH` | ✅ | Workspace root holding the canonical checkouts |
| `REPOSITORY_MANAGER_WORKTREE_ROOT` | ✅ | Root under which linked worktrees live (`/home/app/worktrees`) |
| `REPOSITORY_MANAGER_DEFAULT_BRANCH` | optional | Base branch (default `main`) |
| `WORKSPACE_MANAGEMENTTOOL` / `PROJECT_MANAGEMENTTOOL` | optional | Gate the tool tags on |

`MCP_TOOL_MODE` (`condensed`|`verbose`|`both`) selects the condensed `rm_worktree_*`
tool (used below) vs. the 1:1 verbose actions.

## Tools & actions
| Tool group | Per-operation tools |
|----------------|---------|
| `rm_worktree_*` | `rm_worktree_add`, `rm_worktree_list`, `rm_worktree_remove`, `rm_worktree_merge`, `rm_worktree_sync`, `rm_worktree_prune`, `rm_worktree_bulk_add`, `rm_worktree_audit`, `rm_worktree_prune_merged`, `rm_worktree_reset_branch` |

### Key parameters
- `repo` — repo basename (e.g. `scion-sdk`) or absolute path. Omit for `list`/`prune` across all repos.
- `branch` — the worktree branch (each session uses a distinct branch). Required for
  `add`/`remove`/`merge`/`sync`/`reset_branch`.
- `base` — branch to fork from / sync against (default `main`); `into` — merge target for `merge`,
  or the reset target branch for `reset_branch` (default `main`).
- `adopt` — for `add`: move the canonical checkout's uncommitted WIP onto the new branch via a
  **private ref** (never the shared `refs/stash` stack — see the lane-lifecycle skill's stash
  warning; this is the one sanctioned exception to "never `git stash`").
- `stale_days` — for `audit`: unmerged & quiet longer than this is `stale` (default 14).
- `confirm` — `list` and `audit` read, `add` and `bulk_add` run at once. Every other operation asks
  for confirmation, or takes `confirm=true` from a client that cannot be asked.

## Recipes
Open a session worktree for one repo:
```
rm_worktree_add(repo="scion-sdk", branch="feat/my-change", base="main")
```
Audit the whole workspace (read-only), 21-day staleness threshold:
```
rm_worktree_audit(stale_days=21)
```
Sync a worktree against main, then merge it back:
```
rm_worktree_sync(repo="scion-sdk", branch="feat/my-change", strategy="rebase")
rm_worktree_merge(repo="scion-sdk", branch="feat/my-change", into="main")
```
Safely reclaim only merged worktrees:
```
rm_worktree_prune_merged()
```
Reset a worktree's branch pointer onto another target (e.g. after discarding a bad rebase):
```
rm_worktree_reset_branch(repo="scion-sdk", branch="feat/my-change", into="main")
```

## Gotchas
- `audit` classifies: `merged` (clean + captured in base → prunable), `active` (dirty or recent unmerged),
  `stale` (unmerged & quiet), `dangling` (detached/missing pointer). Only `merged`/`dangling` are auto-pruned.
- `rm_worktree_prune_merged` is destructive — it deletes merged worktrees *and their branches*. Orphaned
  directories (untracked worktree dirs) are report-only and never removed.
- These repos use custom worktree paths; always identify a worktree by its actual `path` from `list`.
- A dirty tree is always classified `active` and `remove` refuses it unless `force=true`.
- Any tool's live action set is self-discoverable: the served `rm_worktree_*` tool list returns the
  current set instead of running anything — use it if this table and the live server ever disagree.

## Related
- **The lane lifecycle around these verbs** (`rm_lane_*`: start → doctor → finish) →
  `repository-manager-lane-lifecycle`. Prefer `rm_lane_start()` over a bare
  `rm_worktree_add()`: it also partitions the build/test/hook state and *proves*
  the isolation, which a bare worktree does not.
- **Landing and reconciling** (`rm_merge_queue_*`) → `repository-manager-merge-and-reconcile`.
  Prefer the queue over `rm_worktree_merge()` into a shared base: the queue gates the
  MERGED tree differentially, lands fast-forward-only under both guards, and prunes for you.
- **Fleet-scale waves and audits** → `repository-manager-fleet-scale-operations`.
- **The governed lifecycle entrypoint** → `repository-manager-development-lifecycle`. These are the
  raw worktree verbs underneath it; prefer the lifecycle skill for one unit of work.
- Enumerating + KG-ingesting repositories (`repository_ingest_repositories`) → the native ingestion tool.
- **Composed by:** the universal-skills `workspace-validator` workflow uses these audits to decide which
  worktrees are safe to prune vs. in-flight.
