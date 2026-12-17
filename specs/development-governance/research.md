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
- D-2: Each tool serves only checkouts of its own location kind. A remote workspace runs its own copy of the tools.
- D-3: `LANE_QUOTA_EXCEEDED` is the stable code of the existing `LaneQuotaError`. The workspace taxonomy adopts it, and arbora passes it through.
- D-4: The manager names win on the wire: `repository`, `checkout_id`, `fence_token` and `idempotency_key`. The connector seam follows them.
- D-5: Arbora reaches `rm_workspace_vcs` through the fleet call path with the checkout id and fence token. The fence token never reaches a page.

## Alternatives

- Let the workspace host run `git worktree add` itself. Rejected: it bypasses the lane lease, the fence token and the containment proof.
- Add a second commit path for the editor. Rejected: `safe_commit` already binds reviewed paths to the gate identity.
- Push straight to the remote from the editor. Rejected: promotion goes through the merge queue.

## Review

- Author: spec author agent IDE-RM
- Reviewer: reviewer-repository-manager
- R-1: R040.1 refused `PATH_ESCAPES_ROOT`, but the canonical code is `PATH_ESCAPE`. Closed by: RM-GOVERNANCE-R040.1
- R-2: `allocate` repeated "with the same checkout_id", but the request carried no such input. It now takes `idempotency_key`. Closed by: RM-GOVERNANCE-R040.1
- R-3: A hunk id over the header changed when other hunks were staged, and a stale id had no refusal. The id now follows the engine recipe, and `HUNK_STALE` covers a missing hunk. Closed by: RM-GOVERNANCE-R040.2
- R-4: `resolve_hunks` of R040.3 had no served operation, and its trigger had no production source. The merge view now writes with `workspace.files.write` and stages by path. Closed by: RM-GOVERNANCE-R040.3
- R-5: The fence token is a bearer credential with no secret rule. Closed by: RM-GOVERNANCE-R040.1
- R-6: The effect of an expired lease on a dirty checkout was not stated. Closed by: RM-GOVERNANCE-R040.1
- R-7: An unknown or foreign `checkout_id` had no refusal. Closed by: RM-GOVERNANCE-R040.2
- R-8: `LANE_QUOTA_EXCEEDED` is outside the workspace taxonomy. Closed by: decided D-3
- R-9: The connector seam `repository-manager-checkout.md` names `repository`, `lease_id` and no fence token. Closed by: decided D-4
- R-10: Arbora R995.1 routes every `workspace.*` call to the workspace host, so no row reaches `rm_workspace_vcs`. Closed by: decided D-5
- R-11: Cited lines of `worktree.py`, `lane_registry.py`, `safe_commit.py` and `merge_queue.py` match the checkout. `PATH_ESCAPE` is absent from the manager code and is planned. Closed by: RM-GOVERNANCE-R040.1
- R-12: The caller chain of R040.1 put arbora between the host and `rm_workspace_checkout`, and R040.2 named the host as its caller. The host calls `rm_workspace_checkout`, and arbora calls `rm_workspace_vcs` with the ids from the host tool `workspace_checkout_ref`. Closed by: RM-GOVERNANCE-R040.1 and RM-GOVERNANCE-R040.2
- R-13: Reconcile check: the tool names `rm_workspace_checkout` and `rm_workspace_vcs`, their actions, `checkout_id` and `fence_token` match the connector contract and `ARBORA-OPS-R995.1`. Closed by: RM-GOVERNANCE-R040
