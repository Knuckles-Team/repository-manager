# RM-GOVERNANCE — Research

Readiness notes for the workspace rows `RM-GOVERNANCE-R040` to `RM-GOVERNANCE-R040.3`.

## Grounding

- Branch allocation: `repository_manager/lane_registry.py:1319` (`LaneRegistry.allocate`), `:1512` (`heartbeat`) and `:1565` (`finish`), row RM-GOVERNANCE-R025.
- Typed refusals: `repository_manager/lane_registry.py:41` (`LaneConflictError`), `:49` (`LaneTransitionError`), `:67` (`StaleLaneFence`) and the quota error at `:53`.
- Isolated checkout: `repository_manager/worktree.py:261` (`WorktreeManager.add`), row RM-GOVERNANCE-R026.
- Containment proof: `repository_manager/worktree.py:1753` (`audit`) and `:901` (`remove`), row RM-GOVERNANCE-R029.
- Reviewed-path commit: `repository_manager/safe_commit.py:613` (`safe_commit`) and `:355` (`_stage_paths`), row RM-GOVERNANCE-R027.
- Queue promotion: `repository_manager/merge_queue.py:885` (`enqueue`) and `:3668` (`run_queue`), row RM-GOVERNANCE-R028.
- Tool registration: `repository_manager/mcp_tools/lane.py:15` (`register_lane_tools`) and `repository_manager/mcp_tools/git.py:232` (`rm_git`).
- Contract: `contracts/workspace-checkout.md`.
- Cross-repo rows: `CONN-WORKSPACE-CONNECTOR-HOST-R001.2` and `ARBORA-OPS-R995.1`, found with `pipelines-hook spec-id-index` once those repositories land.
- Planned and absent: `repository_manager/workspace_checkout.py`, `repository_manager/workspace_vcs.py` and the perf tests do not exist yet.

## Assumptions

- A-1: One lane record per workspace checkout is enough to hold the lease and the fence token. Status: resolved-by-fact `repository_manager/lane_registry.py:1319`. Decision: the checkout tool adds no second record.
- A-2: A git command that stages one hunk is `git apply --cached` of a patch built from the diff. Status: decided D-1. Decision: the tool adds no diff algorithm.
- A-3: The host runs the tool on the machine that holds the checkout. Status: decided D-2. Decision: a request for another host refuses `WORKSPACE_LOCATION_UNREACHABLE`.

## Gap sweep

- crud: RM-GOVERNANCE-R040.1
- consumers: RM-GOVERNANCE-R040
- config: RM-GOVERNANCE-R040.1
- docs: n/a: the tools are described by their MCP schema and the contract file
- observability: RM-GOVERNANCE-R040.2
- security-privacy: RM-GOVERNANCE-R040.2
- performance: RM-GOVERNANCE-R040.1
- deploy: n/a: the tools ship inside the existing package
- non-goals: n/a: remote hosts are reached by running the same tools there, so no cross-host proxy is added

## Contradictions

- same-repo: C-1
- cross-repo-index: none found against the local index of the IDE rows; the consumer rows are filed in their repositories
- constitution: none found
- ecosystem-boundaries: none found; repository-manager keeps worktrees, commits and gates, and the workspace host never runs git for worktrees
- C-1: RM-GOVERNANCE-R025 cites `LaneRegistry.allocate` at line 1317, and the code now has it at line 1319. Resolution: resolved `repository_manager/lane_registry.py:1319`; the new rows cite the current line.

## Decisions

- D-1: Hunk staging builds a patch from one `git diff` pass. The tool holds no second diff.
- D-2: Each tool serves only checkouts on its own host. A remote workspace runs its own copy of the tools.

## Alternatives

- Let the workspace host run `git worktree add` itself. Rejected: it bypasses the lane lease, the fence token and the containment proof.
- Add a second commit path for the editor. Rejected: `safe_commit` already binds reviewed paths to the gate identity.
- Push straight to the remote from the editor. Rejected: promotion goes through the merge queue.

## Review

- Author: spec author agent IDE-RM
- Reviewer: pending-cross-review
- R-1: pending the cross-review phase. Closed by: RM-GOVERNANCE-R040
