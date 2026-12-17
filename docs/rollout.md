# Version propagation

`repository-manager rollout` moves one new version of one package through every
repository that depends on it, transitively and level by level, at the lowest
cost per repository. It validates locally and pushes directly; there is no pull
request and no wait on hosted CI.

```bash
repository-manager rollout preview scion-sdk 0.17.1      # plan only, writes nothing
repository-manager rollout apply   scion-sdk 0.17.1      # commit + validate locally, no push
repository-manager rollout apply   scion-sdk 0.17.1 --push
repository-manager rollout status  scion-sdk 0.17.1
repository-manager rollout drift                         # every reference behind a release
```

The same operations are the MCP tools `rm_rollout_preview`, `rm_rollout_apply`,
`rm_rollout_status` and `rm_rollout_drift`.

## What the plan decides

The workspace manifest lists the repositories. Each is read at its default branch
on the remote (`--source worktree` reads the working tree instead), the planner
builds the dependency graph and the transitive dependents come back by level.
Archived repositories (the forge's flag) are left out. For each dependent:

| action | meaning |
|--------|---------|
| `range` | a range excludes the version (or `--raise-floor`): edit the range, relock, bump, changelog |
| `lock-only` | every range admits it; only the lock is behind: relock, no new package version |
| `release-only` | the source admits it but the published release does not: bump and release |
| `unaffected` | nothing to do |

Ranges follow the compatibility contract: `>=<floor>,<<next breaking version>`. A
package states its promise with `[tool.compat] breaking = "major"` or `"minor"` in
its `pyproject.toml`; otherwise a minor step breaks below 1.0 and a major step from
1.0. A repository that depends on several moved packages is changed once. A row
waits for any workspace dependency of it that is released in the same propagation.

In a connector repository a push of a new version to the default branch is itself a
release, because the shared pipeline tags and publishes it. The preview marks those
rows, and `apply` pushes only after validation passed and only with `--push`.

## Configuration

`propagation.yml` in the arbora configuration directory (or `--config`) declares the
commands that vary by operator; the public repository names none of them.

```yaml
executor: {command: [run-tests, "{worktree}"], timeout: 3600}
prepare:  {command: [prepare-it, "{worktree}"], file: /path/prepare-it, sha256: <digest>}
publish:  {command: [publish-it, "{worktree}", "{version}"]}
relock:   {python: [uv, lock, --upgrade-package, "{package}", --refresh]}
jobs: 8
```

Placeholders: `{repo}`, `{name}`, `{lane}`, `{worktree}`, `{package}`, `{version}`,
`{candidate}`, `{commit}`, `{branch}`. A `file` with `sha256` refuses a command that
changed after review. With `publish` declared, the validated artifact is published
before the push, so the pipeline's auto-tag finds the version served and does nothing.

## Resume and drift

The ledger (XDG state, JSONL, keyed by package, version and repository) records each
stage with the commit it applies to. A re-run continues; a pushed row is never touched,
a published row never republished, and a row whose default branch moved is recommitted.

`drift` lists every reference behind the latest release on three surfaces: `main`,
`published` (what the latest published release requires) and `deployed` (image tags).
It exits non-zero while anything is listed and is empty after a completed propagation.
