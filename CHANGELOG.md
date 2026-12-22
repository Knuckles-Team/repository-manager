# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [4.0.0] - 2026-12-22

The version follows 3.6.0, which the package index already holds.

### Added
- `rm_repository_hydrate` loads every file of a registered checkout's resolved revision into the engine and returns the receipt.
- `index_repository` returns the changed files of a registered checkout as index pages with their state.
- `repository_file`, `repository_tree`, `repository_blame` and `repository_search` read from the engine first; an engine that cannot be reached is a refusal.
- `rm_materialize` puts one approved change proposal into the merge queue and returns the receipt.
- `rm_merge_queue_pause` and `rm_merge_queue_resume` hold the queue of a repository while its history is rewritten.
- `rm_rollout_preview`, `rm_rollout_step` and `rm_rollout_drift` carry a package version through its dependents: edit, relock, bump, validate, release and image, each step with a receipt. A stopped run continues where it was.
- The packaged workspace seed is the public part of the workspace manifest.

### Changed
- Every served tool declares its effect. Leasing a worktree or lane, opening a branch, staging and committing locally are ordinary writes and run at once. Every other tool that changes something carries the destructive hint and runs only after confirmation or with `confirm=true`; unattended callers of push, merge, remove, clone, build, install, validate, hydrate, import, ingest and materialize tools must pass it.
- `rm_worktree_audit` only reads; `rm_worktree_prune_merged` removes merged worktrees.
- The project, branch and skill reads answer with objects (`count` plus the list or map).
- `repository_manager_git_action` runs only listed Git commands inside one repository. It refuses other programs, global options, remotes given as an address, forced pushes and skipped hooks (`COMMAND_REFUSED`), and takes no `env`.
- Versions are planned and written with autoversioner, all files or none.
- A manifest sync that would remove a whole section from the packaged seed stops and names it (`MANIFEST_SECTION_LOST`).
- `dry_run`, `fleet` and `start` are offered only by the `rm_gates_*` tools that use them.

### Removed
- The settings `bulk_bump`, `bulk_push`, `wait_minutes`, `updates` and `exclude` of a maintenance phase, and the setting comparison of the phase report. They started nothing; a manifest that still has one is refused. A phase only says which way dependencies may point.
- The `rm_concepts_*` tools, their command line, the skill `repository-manager-concept-coordination` and the prompt `repository-manager-concept-steward`. Every change through them was refused, because the authority they need does not exist.
- `rm_rollout_plan` and `rm_rollout_release`; use `rm_rollout_preview` and `rm_rollout_step`.
- `rm_git_raw` (always refused), `rm_gates_repos` (never an action), `repository_manager_set_threads` and `repository_manager_load_projects_from_yaml` (their effect ended with the call).

### Fixed
- The phase check knows the connectors again. It looked for them under `agents`, so every one of them counted as a repository without a phase. A repository without a Python package is named in `notes` with the reason and is no error. Files under `e2e` count as tests.
- The packaged workspace seed lists `arbora-ide` and the selector `core-projects`, and every public project has a phase.
- The bulk and workspace `repository_manager_*` tools work on the loaded manifest; they always saw an empty project list.
- `rm_gates_audit_fail_fast`, `rm_gates_xdist_plan` and `rm_gates_xdist_apply` accept repository names and `fleet`.
- `rm_remote_workers_register_worker` and `rm_remote_workers_receive_artifact` apply their documented defaults.
- `rm_lane_env` creates no directories.
- `repository_manager_cleanup_artifacts` reports a refusal or a skip.

## [3.5.12] - 2026-12-03

### Added
- Source changesets: `rm_source_tree`, `rm_source_blob`, `rm_source_diff`, `rm_source_history`, `rm_source_blame`, `rm_source_commit`, `rm_source_land` and `rm_source_revert` over the SDK source client, plus `rm_source_import` (incremental git history import with tree-hash verification), mirror sync after a landing (`MIRROR_DIVERGED`, never forced) and `rm_source_wave_step`.
- Fleet history rewrite mechanics: quarantined ref staging with backup refs (`history_identity.transaction`) and lease-protected per-remote publication receipts (`history_identity.publish`).
- Heavy gates lease one slot of an inventory host (`HostLease`, `load_host_capacity`, `hold_host_lease`) when `REPOSITORY_MANAGER_HOST_INVENTORY_FILE` is set; no free slot defers the gate.
- Every gate run writes its complete output to a log file (`RepoScanResult.log_path`); an interrupted run has none.
- Worktree removal drops the branch's backup refs and build scratch and logs the cleanup; `prune` also prunes the package-manager cache.

## [3.5.11] - 2026-12-03

### Changed
- Require scion-sdk 0.14.1. The server starts under the SDK's served-security profile and its owner-approval check.

## [3.5.7] - 2026-10-30

### Fixed
- `rollout` relocks (`uv lock`, no upgrade) after the patch bump so `uv.lock` records the package's new own version and connector lock-coherence tests pass.
- `rollout` runs the repo's full pre-commit (also `.config/pre-commit.yaml`; `uvx pre-commit` when not installed) and stages hook-rewritten files.
- `default_runtime_manifest_path` resolves to `~/.config/arbora/workspace.yml` (`ARBORA_CONFIG_DIR` overrides); the old location is gone.

## [3.5.6] - 2026-10-30

### Added
- `repository-manager rollout` (MCP `rm_rollout`, RM-RELEASE-R009): a deterministic,
  resumable dependency-floor rollout. Selects the workspace group ∩ non-archived repos ∩
  repos declaring the dependency, plans into an XDG-state JSONL ledger, and per repository
  (fresh worktree off origin/main, bounded parallelism) sets `>=X,<next-minor`, relocks and
  verifies the lock, patch-bumps, adds a CHANGELOG entry, regenerates spec status, runs
  pre-commit, commits with the repo identity, opens a PR and arms `--auto --rebase`.
  `rollout status` reports merged/failing/pending; `rollout release` tags after merge.

### Removed
- Phased bump/push (`--maintain`, `--push`, `--bump`, `--phase`, MCP `phased_push`,
  `rm_projects` auto_bump/auto_push, the phased-push runner timer) and its docs. It pushed
  straight to main, named pre-rename packages and never raised a floor or relocked.

## [3.5.5]

### Fixed
- **Windows portability (RM-GOVERNANCE-R032)** -- the package no longer assumes a POSIX host.
  New `repository_manager/portable_fs.py` is the single platform seam: descriptor-anchored
  operations (`operation_boundary`) fall back to lstat-verified, token-addressed directory
  handles where `dir_fd`/directory descriptors do not exist (no more `/proc/self/fd` paths or
  `pass_fds` on Windows); state/config/cache directories resolve to `%LOCALAPPDATA%`/`%APPDATA%`
  when no XDG variable is set (`worktree`, `capacity_store`, `gate_ledger`, `lane_registry`,
  `workspace_manifest`); process groups terminate via `Popen.terminate`/`taskkill /T /F` instead
  of `os.killpg`/`signal.SIGKILL` (`repository_manager`, `process_supervisor`,
  `merge_queue_runner`); directory links fall back to junctions when symlinks are not permitted;
  `os.open` reads/writes add `O_BINARY` so digests are not corrupted by newline translation;
  directory fsync is a no-op on Windows instead of a swallowed `OSError`; `O_NOFOLLOW` is optional
  on Windows (callers already `lstat`-reject links); path containment is case-folded;
  `cmd.exe` replaces `bash -c` for unwrapped stages; the child-env allowlist keeps the Windows
  process variables. `windows-ci.yml` now runs import-safety and the unit tests as real (non
  report-only) steps via `uv run`.

## [3.5.4]

### Changed
- Require `scion-sdk[mcp]>=0.6.4,<0.7.0`; imports move from `agent_connector_sdk` to `scion_sdk`; `uv.lock` relocked.

### Added
- **Dependency-readiness gate (CONCEPT:RM-DEP-READY)** — `repository_manager/dependency_readiness.py`,
  a pluggable artifact-availability predicate (`IndexBackend` protocol; `PyPISimpleIndexBackend`
  default, over the PEP 503/691 Simple Repository API — never a hardcoded `pypi.org`, honors
  `UV_INDEX_URL`/`PIP_INDEX_URL`/`[tool.uv.index]`) closing the blind-sleep gap in `phased_push`:
  **Layer 1** — a new `[manual, pre-push]` local hook (`dependency-readiness`) reads a repo's own
  declared PEP 440 constraints on other fleet packages (scoped via `workspace.yml`, excluding the
  non-package `images`/`services` subdirectory trees) and fails the push when none of the
  configured index's published versions satisfy one, naming the package, the declared constraint,
  and what's actually available — proven live against `agent-utilities`' real, currently-unsatisfiable
  `epistemic-graph[full]>=2.23.2,<3.0.0` (PyPI holds only `2.23.0`) and `agent-utilities>=2.0.0,<3.0.0`
  (PyPI holds only `1.26.4`) constraints. **Layer 2 (gate-driven, not polling)** — `Git.phased_push`
  decides a phase transition by RUNNING each downstream repo's own pre-push gate
  (`dependency_readiness.await_gate_readiness` → `gates.run_gate_stage(path, "heavy",
  hook_ids=["dependency-readiness"])` — the SAME call `Git._gate_before_push` makes before that
  repo's own real push), retrying with bounded exponential backoff up to a `wait_minutes` ceiling
  and **aborting the wave** (never advancing) if every attempt still fails, naming the specific
  failing repo and constraint. `wait_minutes` is kept, repurposed from a sleep duration into that
  retry ceiling, so existing `workspace.yml` manifests need no migration. A downstream repo that
  hasn't yet adopted the hook (gradual fleet rollout) is treated as unverifiable and blocks, never
  silently passes. Supersedes an earlier poll-the-package-index-directly design
  (`dependency_readiness.await_constraints`, removed) that duplicated Layer 1's own check in a
  second implementation — one mechanism now decides both "is this phase transition ready" and
  "will this repo's own push succeed", because they're the same call. `gates.run_gate_stage` gained
  a `hook_ids` parameter so a retry loop can rerun one fast network-bound hook instead of a repo's
  entire heavy suite (pytest, mypy, ...) on every attempt. `Git.phased_push`'s `bulk_push` phases
  (e.g. "Phase 5: Agents") also gained a scope guard — they resolve against the WHOLE workspace
  manifest's project map, which also holds every `images/`/`services/` infra repo, so bulk_push now
  skips those trees by construction, plus a newly-wired declarative `exclude` (fnmatch-on-name)
  phase field for explicit exclusions. Distinguishes index-unreachable from version-absent in every
  Layer-1 message, with a brief retry for the publish-but-not-yet-CDN-visible window, and one
  loud/audited override (`RM_DEPENDENCY_READINESS_OVERRIDE_REASON`) — never a silent skip. Fleet
  rollout via `scripts/sweep_dependency_readiness_hook.py` (same indentation-safe injection
  technique as the two-tier model's own sweep) — **a prerequisite for the gate-driven barrier to
  ever pass on a real fleet push**, since a downstream repo without the hook is treated as
  unverifiable, not silently ready.
- **Universal merge queue (CONCEPT:RM-MERGE-QUEUE)** — `repository_manager/merge_queue.py`, a
  **repo-agnostic** serialized merge queue: per-repo append-only candidate store, differential
  gating against a base ref, regenerate-on-land, guarded prune, the `reconciliation-merge` lease,
  fold-by-`recorded_at` ordering, optimistic batching with bisection, and fast-forward-only landing
  under BOTH `lanes.guarded_tree_mutation` and `canonical_guard.guarded_canonical_mutation`.
  Gates are **declarative and per repository** (`.mergequeue.yaml`) — the queue never knows what a
  gate is, only how to run one and compare its result against the base ref. Ported from
  `agent_utilities.governance.merge_queue`, which can serve only agent-utilities; the au queue is
  untouched and stays live (see `docs/merge-queue.md` for the migration plan).
- **`--merge-queue {enqueue,status,withdraw,run,config}` CLI verbs** and the **`rm_merge_queue` MCP
  tool**, both thin marshallers over one `merge_queue.dispatch()` action core. Exit 75
  (`EX_TEMPFAIL`) means another runner holds the repository's lease — defer, do not retry.
- **`mergequeue_presets/`** — shipped gate declarations for `epistemic-graph`
  (`cargo check --all-features` + clippy; the proof of genericity beyond Python — eg has had **no**
  merge queue at all) and `agent-utilities` (pytest + ruff + contract scripts). Presets are inert
  until copied into a repository root, which is what makes adoption per-repo and reversible.
- **`WorktreeManager.delete_merged_branch()`** — public entry to the guarded ref deletion
  (merge-base re-checked at remove time, `refs/lane-backup/<branch>` anchor, `git branch -d` never
  `-D`) so the queue reuses that guard instead of reimplementing it (D-ORC-21).
- **Landing writes the DECLARED base ref, and proves it moved (D-RMD-1)** — `land()` previously ran
  `git merge --ff-only` in the canonical checkout, which merges into whatever `HEAD` is rather than
  into the candidate's declared `base`. It now fully qualifies the ref (`refs/heads/<base>`), moves
  it by `merge --ff-only` only when the canonical checkout genuinely holds that branch and otherwise
  by a compare-and-swap `git update-ref <ref> <new> <expected-old>`, enforces fast-forward-only
  against the BASE ref rather than `HEAD`, and refuses when the base is checked out in another
  worktree. It then **re-reads the ref and asserts it holds the computed commit before anything is
  reported `landed`** — the durable half, which catches a wrong write target even with the bug still
  in place. Previously the queue can report `landed` while the base never moved, after which the
  guarded prune removed the branch *as landed*: silent, positive, and self-erasing. A non-existent
  base ref is now refused once at `run_queue` entry with an actionable message.
- **Pre-commit data-loss guard (D-ORC-37)** — `refuse_precommit_on_dirty_tree()` refuses to run any
  pre-commit gate against a tree holding uncommitted work (pre-commit checks unstaged changes out
  of the tree while hooks run; a crash in that window loses them, D-OB-12), and every gate run gets
  a partitioned `PRE_COMMIT_HOME` so a crash can never orphan another lane's patch and the store's
  SQLite `db.db` can never lock against another lane's.

### Added
- **`rm_worktree audit` action (CONCEPT:RM-WORKTREE-AUDIT)** — classifies each worktree / repo git
  state as merged (safe to prune), active (in-flight), stale, or dangling, with per-repo unpushed
  detection and orphan listing. Read-only by default; `prune_merged` is opt-in.
- **Audit-aware worktree hygiene in the release flow** — `Git.worktree_hygiene()` is chained as a
  report-only step into `rm_projects validate` (`auto_bump`/`auto_push`); `prune_worktrees=true`
  switches it to audit-aware cleanup that replaces the prior blind worktree reaping.
- **Fast pre-push gate** — `_gate_before_push` runs the repo's own CI gates (`pre-commit run
  --all-files` with `SKIP=pytest`) before each repo's push so a `--no-check` phased commit can't
  ship a commit the repo's CI then rejects. No-op for repos with nothing to push or no
  `.pre-commit-config.yaml`; a tooling/env failure never blocks a push (only a real hook failure
  does); toggle with `RM_GATE_BEFORE_PUSH=false` (default on).

### Changed
- **Pre-push gate scopes per-file hooks to the pushed diff** — runs `pre-commit run --files
  <git diff @{u}..HEAD>` instead of `--all-files`, so ruff/mypy no longer re-check the whole repo on
  every push (`always_run` guardrail gates still run fully; falls back to `--all-files` when the diff
  can't be computed).

### Fixed
- **`dispatch_build` (P0.7) was unreachable from either adapter** — the action that stages an
  immutable commit SHA onto a registered remote host's own local disk over SSH and runs a build
  command there (`repository_manager.remote_worker_actions.dispatch_build`, built and unit-tested
  against a fake SSH transport, and previously validated live against R82X) predated both the CLI's
  `--remote-workers` `choices=[...]` list and the `rm_remote_workers` MCP tool's parameter set, so
  neither had been updated to expose it — it was reachable only via a direct Python import of
  `remote_worker_actions.dispatch(...)`. Surfaced and re-validated live against R82X while
  diagnosing that host's NFSv4 delegation-reaper livelock (2026-08-13; see
  `docs/architecture/nfs-buildhost-migration.md`), where it is exactly the mechanism build/CI hosts
  should use instead of a shared NFS-mounted repository. Now wired into both: `--remote-workers
  dispatch_build` is a valid CLI choice, and `rm_remote_workers` gained `command`/`workdir`, with
  CLI/MCP parity tests (`tests/test_rmdd20_remote_worker_surfaces.py`) proving both adapters reach
  it identically, including a real `argparse`-level subprocess test (the existing parity tests all
  bypass `argparse` by building the CLI's `Namespace` directly, which is exactly why the gap
  went unnoticed).
- **Worktree prune can remove an active lane's branch ref (CONCEPT:RM-PRUNE-GUARD, `D-FE-9`)** —
  `rm_worktree audit --prune-merged` treated a `merged` classification as authorisation to remove a
  worktree and run `git branch -D`. It removed a live lane's `agent-utilities` worktree *and* its
  branch mid-run; the commits survived only as dangling objects. `merged` was a correct reading —
  the lane had merged an intermediate chunk back to `main` and kept working — which is the point:
  mergedness is not vacancy, and a scan-time classification is not a remove-time authorisation.
  Now: `merged` also requires `behind > 0` (so a worktree still sitting on `base` — a lane
  that has not started — is `active`, reported as `at_base`, never prunable); every removal runs
  inside `agent_utilities.governance.lanes.guarded_tree_mutation` with `_branch_state` re-derived
  under that lease; git's own `worktree lock` is honoured; and branch deletion goes through
  `_delete_merged_branch`, which re-asks `git merge-base --is-ancestor` on the exact tip at deletion
  time, anchors it at `refs/lane-backup/<branch>`, and uses `git branch -d` — never `-D` — so git
  re-decides reachability under its own ref lock. `rm_worktree remove --delete-branch` uses the same
  gate (`--force` covers the recoverable directory, never the ref) and both report `branch_anchor` /
  `branch_kept_reason`.
- **O(jobs+targets) job indexing in `validate`** — the action scanned all `_jobs` for every target
  (O(targets × jobs)) while holding `_jobs_lock` inside the async handler; on a full-workspace run
  that synchronous scan blocked the event loop long enough that concurrent `validate_status` RPCs
  exceeded the MCP client's 300s timeout (the "validator unresponsive" / session-recycle). Now builds
  a per-repo latest-job index once so status stays responsive.
- **`merged` derived from ahead-count** — drops the failing `--is-ancestor` probe that logged
  "Command failed" on every unmerged worktree (`ahead==0` is exactly the is-ancestor result; `merged`
  stays False when the count call fails, which is safer).

## [1.3.55] - 2026-04-29

### Added
- Initial release
