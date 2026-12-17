"""Surface contracts of the workspace host: tool use, links, data locations and roles."""

from scion_sdk.surface_contracts import (
    BusinessRole,
    DataLocation,
    Refusal,
    SurfaceLink,
    ToolStep,
    ToolUseContract,
)

SESSION_SKILL = "glebe-connector-workspace-session"
FILES_SKILL = "glebe-connector-workspace-files"
OPERATOR_PROMPT = "glebe-connector-operator"
DEVELOPER_PROMPT = "glebe-connector-workspace-developer"

_FORBIDDEN = Refusal("WORKSPACE_FORBIDDEN", "the caller is not an authenticated user")
_NOT_FOUND = Refusal(
    "WORKSPACE_NOT_FOUND", "no workspace of this tenant has the identifier"
)
_TRUST = Refusal("WORKSPACE_TRUST_REQUIRED", "the workspace is not trusted")
_ESCAPE = Refusal("PATH_ESCAPE", "the path resolves outside the workspace root")
_MISSING = Refusal("FILE_NOT_FOUND", "no file has the path")
_CONFLICT = Refusal("FILE_CONFLICT", "the file changed since the revision given")
_ILLEGAL = Refusal("WORKSPACE_STATE_ILLEGAL", "the workspace state forbids the call")
_UNREACHABLE = Refusal(
    "WORKSPACE_LOCATION_UNREACHABLE", "the repository manager or location is down"
)
_TOO_LARGE = Refusal("FILE_TOO_LARGE", "the file is over the size limit")
_COMMON = (_FORBIDDEN, _NOT_FOUND)
_PATHS = (*_COMMON, _ESCAPE, _MISSING)

CONTRACTS = (
    ToolUseContract(
        task="open-and-close-a-workspace",
        description="Lease one checkout of a repository branch, work in it, and release it.",
        steps=(
            ToolStep(
                tool="workspace_open",
                params=("repository", "branch", "idempotency_key", "base", "location"),
                result=("id", "state", "trust", "location"),
                refusals=(_FORBIDDEN, _UNREACHABLE),
            ),
            ToolStep(
                tool="workspace_get",
                params=("workspace_id",),
                result=("id", "state", "trust", "environment"),
                refusals=_COMMON,
            ),
            ToolStep(
                tool="workspace_close",
                params=("workspace_id",),
                result=("id", "state"),
                refusals=(*_COMMON, _ILLEGAL),
            ),
        ),
    ),
    ToolUseContract(
        task="inspect-workspaces",
        description="List the workspaces of the acting user and read what the host offers.",
        steps=(
            ToolStep(
                tool="workspace_list",
                result=("id", "repository", "branch", "state", "trust", "rev"),
                refusals=(_FORBIDDEN,),
            ),
            ToolStep(
                tool="workspace_facts",
                result=("id", "repository", "branch", "state", "trust", "rev"),
                refusals=(_FORBIDDEN, _NOT_FOUND),
            ),
            ToolStep(
                tool="workspace_capabilities",
                result=("tenant", "location", "limits", "channels"),
                refusals=(_FORBIDDEN,),
            ),
            ToolStep(
                tool="workspace_checkout_ref",
                params=("workspace_id",),
                result=("checkout_id",),
                refusals=_COMMON,
            ),
        ),
    ),
    ToolUseContract(
        task="decide-workspace-trust",
        description="Read and change whether processes may start in a repository at a location.",
        steps=(
            ToolStep(
                tool="workspace_trust_get",
                params=("workspace_id",),
                result=("principal", "repository", "location", "state"),
                refusals=_COMMON,
            ),
            ToolStep(
                tool="workspace_trust_set",
                params=("workspace_id", "event"),
                result=("state", "rev"),
                refusals=(*_COMMON, _ILLEGAL),
            ),
        ),
    ),
    ToolUseContract(
        task="browse-and-read-files",
        description="List a directory, stat a path and read a byte range of a file.",
        steps=(
            ToolStep(
                tool="workspace_files_list",
                params=("workspace_id", "path", "cursor"),
                result=("entries", "next_cursor"),
                refusals=_PATHS,
            ),
            ToolStep(
                tool="workspace_files_stat",
                params=("workspace_id", "path"),
                result=("name", "kind", "size", "rev"),
                refusals=_PATHS,
            ),
            ToolStep(
                tool="workspace_files_read",
                params=("workspace_id", "path", "offset", "length"),
                result=("content", "encoding", "rev", "next_offset"),
                refusals=(*_PATHS, _TOO_LARGE),
            ),
        ),
    ),
    ToolUseContract(
        task="edit-files",
        description="Write against a read revision, create, rename and delete files.",
        steps=(
            ToolStep(
                tool="workspace_files_write",
                params=(
                    "workspace_id",
                    "path",
                    "content",
                    "if_match",
                    "idempotency_key",
                ),
                result=("path", "rev", "size"),
                refusals=(*_PATHS, _CONFLICT, _TOO_LARGE),
            ),
            ToolStep(
                tool="workspace_files_create",
                params=("workspace_id", "path", "idempotency_key", "kind", "content"),
                result=("name", "kind", "rev"),
                refusals=(*_PATHS, _CONFLICT),
            ),
            ToolStep(
                tool="workspace_files_rename",
                params=("workspace_id", "path", "new_path", "idempotency_key"),
                result=("name", "kind", "rev"),
                refusals=(*_PATHS, _CONFLICT),
            ),
            ToolStep(
                tool="workspace_files_delete",
                params=(
                    "workspace_id",
                    "path",
                    "idempotency_key",
                    "recursive",
                    "confirm",
                ),
                result=("removed", "truncated"),
                refusals=_PATHS,
            ),
        ),
    ),
)

_FILE_TOOLS = (
    "workspace_files_list",
    "workspace_files_stat",
    "workspace_files_read",
    "workspace_files_write",
    "workspace_files_create",
    "workspace_files_rename",
    "workspace_files_delete",
)

_BOTH = (OPERATOR_PROMPT, DEVELOPER_PROMPT)

LINKS = (
    SurfaceLink(
        task="open-and-close-a-workspace",
        tools=("workspace_open", "workspace_get", "workspace_close"),
        prompts=_BOTH,
        skills=(SESSION_SKILL,),
    ),
    SurfaceLink(
        task="inspect-workspaces",
        tools=(
            "workspace_list",
            "workspace_facts",
            "workspace_capabilities",
            "workspace_checkout_ref",
        ),
        prompts=_BOTH,
        skills=(SESSION_SKILL,),
    ),
    SurfaceLink(
        task="decide-workspace-trust",
        tools=("workspace_trust_get", "workspace_trust_set"),
        prompts=_BOTH,
        skills=(SESSION_SKILL,),
    ),
    SurfaceLink(
        task="browse-and-read-files",
        tools=_FILE_TOOLS[:3],
        prompts=_BOTH,
        skills=(FILES_SKILL,),
    ),
    SurfaceLink(
        task="edit-files",
        tools=_FILE_TOOLS[3:],
        prompts=_BOTH,
        skills=(FILES_SKILL,),
    ),
)

LOCATIONS = (
    DataLocation(
        name="workspace-host",
        holds=("WorkspaceHost", "Workspace"),
        instance="the workspace host of the tenant at its location",
        read_tool="workspace_facts",
        store="workspace state directory",
        route_param="location",
        federation_key="id",
    ),
)

ROLES = (
    BusinessRole(
        name="workspace developer",
        description="Edit a repository branch in a leased, trusted workspace without leaving the editor.",
        tasks=(
            "open-and-close-a-workspace",
            "browse-and-read-files",
            "edit-files",
            "decide-workspace-trust",
        ),
    ),
)
