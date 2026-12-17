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
repository-manager rollout step scion-sdk 0.17.1 --step image --repo svc-a   # one step, typed receipt
```

`--ecosystem rust|node` moves a Cargo or npm package instead of a Python one.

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
| `release-only` | the source admits it but the published release does not, or main declares a version the index does not serve (or never served): release that version, bumping only when the index already has it |
| `unaffected` | nothing to do |

The next version of a row is above everything already out: the highest of main's
version, the highest non-yanked final release the index serves and the highest `v*`
tag, raised by `--bump` (default `patch`), or by `--ahead-bump` (default `minor`) when
that highest is not main. Such a row carries `skipped_ahead` with the reason. A
pre-release never raises the floor, and a number the index ever served (a yanked one
included) is never reused. Before a declared publish and before a push the index is
read again and a version not above the served one is refused, naming both numbers.

A requirements file is a second list of dependencies: it is never edited, the preparation
step deletes it when nothing reads it, and `drift` still counts it. A bump that leaves a package
at its old version fails the row.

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
publish:  {command: [publish-it, "{worktree}", "{new_version}"]}
release:  {command: [release-it, "{worktree}", "{new_version}"]}   # must print a sha256: digest
image:    {command: [image-it, "{worktree}", "{commit}"]}          # must print a sha256: digest
relock:   {python: [uv, lock, --upgrade-package, "{package}", --refresh]}
relock_self: {rust: [cargo, update, --workspace]}   # after the bump: the lock records the repository's own version
jobs: 8
```

Placeholders: `{new_version}` (the repository's own new version), `{digest}`, `{repo}`, `{name}`, `{lane}`, `{worktree}`, `{package}`, `{version}`,
`{candidate}`, `{commit}`, `{branch}`. A `file` with `sha256` refuses a command that
changed after review. With `publish` declared, the validated artifact is published
before the push, so the pipeline's auto-tag finds the version served and does nothing.

## Release, image and the next level

After the push a row is released and imaged. Where the shared pipeline releases a
push, or the artifact went out before it, the release is confirmed by the index
serving the new version, and the receipt carries the digest the index serves.
Otherwise the declared `release` command runs on the pushed commit. The `image`
command builds the pushed commit; a row that only relocks is imaged and never
released. Each receipt names the commit and the digest. A version the index does
not serve yet leaves the row `pushed` and the rows behind it `waiting`; nothing
polls, and the next run continues. With `--push`, a released level lets the next
one start in the same run.

`step` runs exactly one of commit, validate, publish, push, release and image for
one repository and prints its receipt, so a job runner can drive the steps.

## Resume and drift

The ledger (XDG state, JSONL, keyed by package, version and repository) records each
stage with the commit it applies to. A re-run continues; a pushed row is never touched,
a published row never republished, and a row whose default branch moved is recommitted.

`drift` lists every reference behind the latest release on three surfaces: `main`,
`published` (what the latest published release requires) and `deployed` (image tags).
It exits non-zero while anything is listed, or while the packaged seed manifest
differs from the public projection of the canonical one, and is empty after a completed propagation.
