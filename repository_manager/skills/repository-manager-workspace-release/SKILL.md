---
name: repository-manager-workspace-release
skill_type: skill
description: >-
  Move one package version through everything that depends on it and manage the `workspace.yml` manifest — via `rm_rollout` (or `repository-manager rollout`) and `rm_workspace_<op>`. Dependents come from the workspace graph; each is validated locally before any push. Use for "move scion-sdk 0.17.1 through the connectors", "what is behind the released version", or scaffolding/saving `workspace.yml`.
license: MIT
tags: [repository-manager, release, rollout, dependency, workspace, mcp]
metadata:
  author: Knuckles-Team
  version: '2.0.0'
---
# Repository Manager — Workspace Release (version propagation)

Scope: Move one package version through everything that depends on it and manage the `workspace.yml` manifest — via `rm_rollout` (or `repository-manager rollout`) and `rm_workspace_<op>`. The dependents, transitively and by level, are read from the real workspace graph; each gets the cheapest sufficient action; the repository's own tests run against the candidate through the declared executor before anything is pushed. Use for "move scion-sdk 0.17.1 through the connectors", "what is behind the released version", or scaffolding/saving `workspace.yml`. Do NOT use for per-project validation (repository-manager-workspace-validation) or bulk clone/pull/push (repository-manager-bulk-git-operations).

A propagation takes one package and one version. Per dependent it chooses one action:
`range` (a range excludes the version, or the floor must rise: edit the range by the
package's compatibility contract, relock, bump, changelog), `lock-only` (every range
already admits it: relock only, no new package version) or `unaffected`.

## When to use
- Preview the plan: per repository the action, the references that change and the level (`preview`, writes nothing).
- Commit, validate and optionally push the ready dependents (`apply`).
- Read the ledger (`status`) and the references still behind the released version (`drift`).

## Tools & actions
| Tool group | Per-operation tools relevant here |
|----------------|---------|
| `rm_rollout` | actions `preview`, `apply`, `status`, `drift` |
| `rm_workspace_*` | `rm_workspace_fleet_evidence_check`, `rm_workspace_list`, `rm_workspace_list_branches`, `rm_workspace_setup`, `rm_workspace_template`, `rm_workspace_save` |

CLI:
```
repository-manager rollout preview scion-sdk 0.17.1
repository-manager rollout apply   scion-sdk 0.17.1 [--push]
repository-manager rollout status  scion-sdk 0.17.1
repository-manager rollout drift   [scion-sdk]
```

## Pushing a version bump is a release
In a connector repository a pushed commit that carries a new version is tagged and
published by the shared pipeline. `apply` pushes only with `--push`, only a commit whose
validation receipt is bound to it, and the preview marks every row whose push releases.

## Recipes
```
rm_rollout(action="preview", package="scion-sdk", version="0.17.1")
rm_rollout(action="apply", package="scion-sdk", version="0.17.1")
rm_rollout(action="drift")
```

## Gotchas
- Preview first; it reads each repository at `origin/<default>` and writes nothing.
- Re-running `apply` resumes from the ledger: a committed row is never re-bumped, a pushed row is never touched.
- A dependent that waits for another's release (a moved package it also depends on) is reported `waiting`.
- `save` overwrites `workspace.yml` — pass an explicit `yml_path` when you don't want the default.

## Related
- `repository-manager-workspace-validation` — per-project validation.
- `repository-manager-bulk-git-operations` — bulk clone/pull/push.
- Mechanism: `repository_manager/rollout.py`, `docs/rollout.md`.
