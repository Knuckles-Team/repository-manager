"""What Repository Manager provides to the core (SCION-CONNECTOR-CONTROL-R075.9).

Declared in typed code; the served ``connector://resources`` is derived from it.
The ``PROFILE`` block is what the README and the connector page are rendered from.
"""

from __future__ import annotations

from scion_sdk.manifest.connector_declaration import (
    CapabilityClaim,
    ConnectorDeclaration,
)
from scion_sdk.manifest.connector_profile import (
    ConnectorProfile,
    ProfileExample,
    ProfilePurpose,
    ProfileSetting,
)

PROFILE = ConnectorProfile(
    sentence=(
        "Clone, update, gate, commit, build and release a whole workspace of git "
        "repositories, each change on its own worktree and through a serialized merge queue."
    ),
    asks=(
        "Which repositories are in my workspace, and which branch is each one on?",
        "Run the fast pre-commit gate across every repository I changed and tell me which ones fail.",
        "Start an isolated lane for this fix, and queue it for merge when the gate is green.",
    ),
    example=ProfileExample(
        tool="rm_workspace_list_branches",
        arguments={},
        text="Returns the current branch of every project in the workspace; nothing is changed.",
    ),
    purposes=(
        ProfilePurpose(
            purpose="Git across repositories",
            can_do="Clone, pull, push, stage, commit and run pre-commit on many repositories as tracked jobs you can poll or cancel, and list a hosting service's repositories into the knowledge graph.",
            tools=("rm_git_*",),
        ),
        ProfilePurpose(
            purpose="Workspace",
            can_do="List the workspace's projects and branches, read a README or the project map, and set up, save or template the workspace file.",
            tools=("rm_workspace_*",),
        ),
        ProfilePurpose(
            purpose="Lanes",
            can_do="Start, check, repair and finish an isolated lane of work for an agent or a person.",
            tools=("rm_lane_*",),
        ),
        ProfilePurpose(
            purpose="Worktrees",
            can_do="Add, list, sync, merge, audit, prune and remove linked worktrees without touching the shared checkout.",
            tools=("rm_worktree_*",),
        ),
        ProfilePurpose(
            purpose="Merge queue",
            can_do="Queue a branch for merge, run, pause, resume and withdraw the queue, and read its status.",
            tools=("rm_merge_queue_*",),
        ),
        ProfilePurpose(
            purpose="Projects",
            can_do="Install, build, test and validate projects in bulk, bump versions, update a dependency, clean up artifacts and summarize results.",
            tools=("rm_projects_*",),
        ),
        ProfilePurpose(
            purpose="Gates",
            can_do="Run and re-run the fast and heavy pre-commit gates across repositories and read why one failed.",
            tools=("rm_gates_*",),
        ),
        ProfilePurpose(
            purpose="Builds",
            can_do="Request a content-addressed build, follow it, list its artifacts, explain it and clear old builds.",
            tools=("rm_build_*",),
        ),
        ProfilePurpose(
            purpose="Dependency rollout",
            can_do="Plan, apply, check and release a dependency floor across the repositories that use it.",
            tools=("rm_rollout_*",),
        ),
        ProfilePurpose(
            purpose="Documentation readiness",
            can_do="Preview, apply and verify the documentation artifacts a repository needs before release.",
            tools=("rm_docs_readiness_*",),
        ),
        ProfilePurpose(
            purpose="Remote workers",
            can_do="Register build hosts, stage immutable source on them, dispatch builds and receive the artifacts.",
            tools=("rm_remote_workers_*",),
        ),
        ProfilePurpose(
            purpose="Source changesets",
            can_do="Read trees, files, diffs, history and blame from the engine and commit, land, revert or import changesets.",
            tools=("rm_source_*",),
        ),
        ProfilePurpose(
            purpose="Code reads and indexing",
            can_do="Read a file, tree, blame or path search at a revision from the engine, and index or load a repository revision into it.",
            tools=("rm_code_*", "rm_repository_*"),
        ),
        ProfilePurpose(
            purpose="Approved proposals",
            can_do="Turn one approved proposal into a queued git candidate.",
            tools=("rm_proposal_materialize",),
        ),
    ),
    settings=(
        ProfileSetting(
            name="REPOSITORY_MANAGER_WORKSPACE",
            required=False,
            meaning="Root folder of the workspace; normally injected by the runtime.",
            example="/path/to/workspace",
        ),
        ProfileSetting(
            name="WORKSPACE_YML",
            required=False,
            meaning="The workspace file that lists your repositories.",
            example="workspace.yml",
        ),
        ProfileSetting(
            name="GITHUB_TOKEN",
            required=False,
            meaning="Token for listing and pushing GitHub repositories.",
            example="your_github_token_here",
        ),
        ProfileSetting(
            name="GITLAB_URL",
            required=False,
            meaning="Address of your GitLab instance when you list its repositories.",
            example="https://gitlab.example.com",
        ),
        ProfileSetting(
            name="GITLAB_PRIVATE_TOKEN",
            required=False,
            meaning="Token for listing and pushing GitLab repositories.",
            example="your_gitlab_token_here",
        ),
        ProfileSetting(
            name="REPOSITORY_MANAGER_DEFAULT_BRANCH",
            required=False,
            meaning="Branch the tools treat as the default.",
            example="main",
        ),
        ProfileSetting(
            name="REPOSITORY_MANAGER_THREADS",
            required=False,
            meaning="How many repositories are processed in parallel.",
            example="12",
        ),
        ProfileSetting(
            name="RM_MAX_WORKERS",
            required=False,
            meaning="Upper limit of background workers.",
            example="8",
        ),
    ),
)

DECLARATION = ConnectorDeclaration(
    title="Repository Manager",
    capabilities=(
        CapabilityClaim(id="git", tool="rm_git_add"),
    ),
    profile=PROFILE,
)
