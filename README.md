# Repository Manager

[Pages](https://knuckles-team.github.io/repository-manager/) | [Canopy](https://knuckles-team.github.io/architecture/#repo=repository-manager) | [Organization](https://knuckles-team.github.io/)

[![PyPI](https://img.shields.io/pypi/v/repository-manager)](https://pypi.org/project/repository-manager/) [![License](https://img.shields.io/pypi/l/repository-manager)](LICENSE) [![CI](https://github.com/Knuckles-Team/repository-manager/actions/workflows/connector.yml/badge.svg)](https://github.com/Knuckles-Team/repository-manager/actions/workflows/connector.yml)

Clone, update, gate, commit, build and release a whole workspace of git repositories, each change on its own worktree and through a serialized merge queue.

## What you can ask

- Which repositories are in my workspace, and which branch is each one on?
- Run the fast pre-commit gate across every repository I changed and tell me which ones fail.
- Start an isolated lane for this fix, and queue it for merge when the gate is green.

## Use it through Arbora

```bash
arbora plugin install --harness <harness>
```

`<harness>` is one of `claude-code`, `opencode`, `codex`, `grok`. Then ask your harness to find the tools: `find(intent="Repository Manager tools")`. Arbora serves this connector as the fleet server `repository-manager`.

If `find` does not list the tools, the connector is not enabled in your Arbora yet. Ask the operator of your Arbora to enable `repository-manager`, or start it yourself as below.

Without Arbora, install the package and start the server yourself:

```bash
pip install repository-manager
repository-manager --transport stdio
```

## Example

Returns the current branch of every project in the workspace; nothing is changed.

```python
act(
    op="fleet.call",
    params={
        "server": "repository-manager",
        "tool": "rm_workspace_list_branches",
        "arguments": {},
    },
)
```

## Tools by purpose

105 tools; 44 only read and change nothing. The last column names every tool that changes or removes data.

| Purpose | What you can do | Tools that change or remove data |
|---|---|---|
| Git across repositories | Clone, pull, push, stage, commit and run pre-commit on many repositories as tracked jobs you can poll or cancel, and list a hosting service's repositories into the knowledge graph. | `rm_git_add`, `rm_git_cancel`, `rm_git_clone`, `rm_git_clone_repository`, `rm_git_commit`, `rm_git_commit_code`, `rm_git_pre_commit`, `rm_git_pull`, `rm_git_push`, `rm_git_raw` |
| Workspace | List the workspace's projects and branches, read a README or the project map, and set up, save or template the workspace file. | `rm_workspace_create_project`, `rm_workspace_save`, `rm_workspace_set_threads`, `rm_workspace_setup`, `rm_workspace_template` |
| Lanes | Start, check, repair and finish an isolated lane of work for an agent or a person. | `rm_lane_finish`, `rm_lane_heal`, `rm_lane_start` |
| Worktrees | Add, list, sync, merge, audit, prune and remove linked worktrees without touching the shared checkout. | `rm_worktree_add`, `rm_worktree_audit`, `rm_worktree_bulk_add`, `rm_worktree_merge`, `rm_worktree_prune`, `rm_worktree_remove`, `rm_worktree_reset_branch`, `rm_worktree_sync` |
| Merge queue | Queue a branch for merge, run, pause, resume and withdraw the queue, and read its status. | `rm_merge_queue_enqueue`, `rm_merge_queue_pause`, `rm_merge_queue_resume`, `rm_merge_queue_run`, `rm_merge_queue_withdraw` |
| Projects | Install, build, test and validate projects in bulk, bump versions, update a dependency, clean up artifacts and summarize results. | `rm_projects_build`, `rm_projects_bulk_bump`, `rm_projects_bump_version`, `rm_projects_cleanup_artifacts`, `rm_projects_install`, `rm_projects_test_projects`, `rm_projects_update_dependency`, `rm_projects_validate` |
| Gates | Run and re-run the fast and heavy pre-commit gates across repositories and read why one failed. | `rm_gates_retest`, `rm_gates_run`, `rm_gates_xdist_apply` |
| Builds | Request a content-addressed build, follow it, list its artifacts, explain it and clear old builds. | `rm_build_gc`, `rm_build_request` |
| Dependency rollout | Plan, apply, check and release a dependency floor across the repositories that use it. | `rm_rollout_apply`, `rm_rollout_plan`, `rm_rollout_release` |
| Documentation readiness | Preview, apply and verify the documentation artifacts a repository needs before release. | `rm_docs_readiness_apply` |
| Remote workers | Register build hosts, stage immutable source on them, dispatch builds and receive the artifacts. | `rm_remote_workers_dispatch_build`, `rm_remote_workers_host_loss_reconcile`, `rm_remote_workers_receive_artifact`, `rm_remote_workers_register_worker`, `rm_remote_workers_seed_from_inventory`, `rm_remote_workers_stage_source` |
| Source changesets | Read trees, files, diffs, history and blame from the engine and commit, land, revert or import changesets. | `rm_source_commit`, `rm_source_import`, `rm_source_land`, `rm_source_revert`, `rm_source_wave_step` |
| Code reads and indexing | Read a file, tree, blame or path search at a revision from the engine, and index or load a repository revision into it. | `rm_repository_hydrate` |
| Approved proposals | Turn one approved proposal into a queued git candidate. | `rm_proposal_materialize` |

## Settings

| Setting | Required | What it does |
|---|---|---|
| `REPOSITORY_MANAGER_WORKSPACE` | no | Root folder of the workspace; normally injected by the runtime. |
| `WORKSPACE_YML` | no | The workspace file that lists your repositories. |
| `GITHUB_TOKEN` | no | Token for listing and pushing GitHub repositories. |
| `GITLAB_URL` | no | Address of your GitLab instance when you list its repositories. |
| `GITLAB_PRIVATE_TOKEN` | no | Token for listing and pushing GitLab repositories. |
| `REPOSITORY_MANAGER_DEFAULT_BRANCH` | no | Branch the tools treat as the default. |
| `REPOSITORY_MANAGER_THREADS` | no | How many repositories are processed in parallel. |
| `RM_MAX_WORKERS` | no | Upper limit of background workers. |

Transport, port, TLS profile and telemetry settings that every connector shares come from the SDK (`SCION_*` and `MCP_*`; see the scion-sdk documentation). Secrets are never written to logs.

## Development

```bash
scripts/bootstrap.sh
uv run pytest
```

Architecture and the full environment-variable reference are in [`docs/`](docs/).

## License

MIT. See [LICENSE](LICENSE).
