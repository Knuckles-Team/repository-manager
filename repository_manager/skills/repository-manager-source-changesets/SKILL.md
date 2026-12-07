---
name: repository-manager-source-changesets
skill_type: skill
description: >-
  Read, commit, land and revert engine-held source changesets through the repository-manager rm_source_* MCP tools, import a git history into changesets, and move one repository to engine-primary for a migration wave. Do NOT use for git worktrees (repository-manager-worktree-orchestration) or gates (repository-manager-gate-execution).
license: MIT
tags: [repository-manager, source, changeset, import, mirror, mcp]
metadata:
  author: Knuckles-Team
  version: '1.0.0'
---
# Repository Manager — Source Changesets

Scope: the engine holds file changesets as the source of truth and the git hosts are mirrors. The `rm_source_*` tools read a revision, commit a changeset to a branch, land it on a target, revert it, import git history, and run one migration wave step per repository. Each tool calls the served `source_<operation>` tool of the arbora MCP door; set `ARBORA_MCP_URL` (and `ARBORA_MCP_TOKEN` when the door needs one).

## When to use
- Read a repository at one revision: list the tree, read a file, diff two revisions, read the history or blame a file.
- Commit file changes to a branch as one changeset, land the branch on a target, or revert a revision.
- Import a local git history into the engine as changesets, incrementally.
- Move one repository to engine-primary for a wave, or back to git-primary.

## When NOT to use
- Git worktrees, branches and lanes on disk: `repository-manager-worktree-orchestration` and `repository-manager-lane-lifecycle`.
- Running or reading gates: `repository-manager-gate-execution`.
- Merging git branches in a checkout: `repository-manager-merge-and-reconcile`.

## Tools
| Tool | Effect | Key parameters |
|---|---|---|
| `rm_source_tree` | read | `repository_id`, `ref`, `path_prefix`, `page_size`, `continuation` |
| `rm_source_blob` | read, content comes back as `content_base64` | `repository_id`, `ref`, `path`, `digest` |
| `rm_source_diff` | read | `repository_id`, `ref`, `base_ref`, `path_prefix` |
| `rm_source_history` | read | `repository_id`, `ref`, `path_prefix` |
| `rm_source_blame` | read | `repository_id`, `ref`, `path` |
| `rm_source_commit` | write | `repository_id`, `branch`, `base_revision`, `message`, `changes` (each has `path`, `operation` put or delete, and `content_base64` or `blob_digest`) |
| `rm_source_land` | write | `repository_id`, `branch`, `target`; with `repo_path`, `bridge_remote` and `mirror_targets` it also pushes the landed commit to the mirrors |
| `rm_source_revert` | write | `repository_id`, `branch`, `revision` |
| `rm_source_import` | ingest, idempotent | `repository_id`, `repo_path`, `remote`, `refs`, `first_commit`, `last_commit` |
| `rm_source_wave_step` | write | `wave`, `repository_id`, `repo_path`, `entry_criteria`, `reverse`, `mirror_targets` |

## Engine content: indexing, hydration and code reads

The same engine that holds changesets is filled and read through these tools:

| Tool | Effect | Key parameters |
|---|---|---|
| `index_repository` | read + ledger, writes nothing to the engine | `repository`, `index_state`, `semantic_mode`, `repo_path` |
| `rm_repository_hydrate` | write, hydrates one revision into the engine through the SDK snapshot transport | `repository_id`, `ref` |
| `repository_file` | read | `repository`, `ref`, `path` |
| `repository_tree` | read | `repository`, `ref`, `path` |
| `repository_blame` | read | `repository`, `ref`, `path` |
| `repository_search` | read, case-insensitive path search | `repository`, `query`, `ref` |

`index_repository` returns the changed-file pages against the connector's
digest ledger (carry its `index_state` into the next run); `rm_repository_hydrate`
pages every file of one immutable revision into the engine and reports the
receipt's `revision`, `batch_count` and `manifest_digest`. The four code-read
tools answer from the engine first: the registered clone serves a read only
when the engine reports the repository `not_found`, and an unreachable engine
is a reported failure — never a silent local-only downgrade.

## Steps
1. Read the branch head with `rm_source_history(repository_id=<repo>, ref=<branch>)`.
   Verify the first entry names the head revision and that `continuation` is empty.
2. Commit with `rm_source_commit(repository_id=<repo>, branch=<branch>, base_revision=<head>, message=<text>, changes=[...])`.
   Verify the result carries a new revision.
3. Land with `rm_source_land(repository_id=<repo>, branch=<branch>, target=<target>)`.
   Verify the receipt carries a `revision`.
4. Undo a landed change with `rm_source_revert(repository_id=<repo>, branch=<branch>, revision=<revision>)`.
   Verify the result is not `refused`.
5. Import history with `rm_source_import(repository_id=<repo>, repo_path=<clone>)`.
   Verify a second run adds no changesets.
6. Move a repository one wave with `rm_source_wave_step(wave=<wave>, repository_id=<repo>, repo_path=<clone>, entry_criteria={...})`.
   Verify the receipt has `status: ok` and a digest.

## Failure recovery
| Failure | Cause | Recovery |
|---|---|---|
| `status: refused`, reason `conflict` | The branch moved since `base_revision` | Read the head again with `rm_source_history`, rebase the changes on it and commit again |
| `IMPORT_TREE_MISMATCH` | A changeset tree differs from its commit | Stop, keep the earlier changesets and report the commit to the repository owner |
| `IMPORT_SHALLOW_HISTORY` | The clone is shallow | Fetch the full history with `git fetch --unshallow` in the clone, then import again |
| `MIRROR_DIVERGED` | A mirror holds a commit the engine does not | Report it; never force a mirror and never edit one by hand |
| `ARBORA_MCP_URL is not configured` | The door address is missing | Set `ARBORA_MCP_URL` (and `ARBORA_MCP_TOKEN`) and call the tool again |
