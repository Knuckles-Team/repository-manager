"""The workspace host of the Arbora IDE, served through the connector SDK."""

from __future__ import annotations

import typing
from typing import Any

from pydantic import BaseModel
from scion_sdk.connector import Connector
from scion_sdk.connector_hooks import RegistrationContext
from scion_sdk.mcp.actor_binding import ACTOR_REQUIRED_META
from scion_sdk.mcp.descriptors import (
    OperationDescriptor,
    ScopeRegistryEntry,
    register_operation_descriptors,
)
from scion_sdk.mcp.tool_surface import registered_tools

from glebe_connector import facts
from glebe_connector.api_client import WorkspaceApi
from glebe_connector.auth import get_client
from glebe_connector.processes import channels

__all__ = ["SCOPES", "TOOL_SCOPES", "WorkspaceApi", "connector"]

READ, WRITE, EXEC = "workspace:read", "workspace:write", "workspace:exec"

#: The required scope of each served tool: reads, writes and process starts.
TOOL_SCOPES: dict[str, str] = {
    "workspace_list": READ,
    "workspace_facts": READ,
    "workspace_get": READ,
    "workspace_open": WRITE,
    "workspace_close": WRITE,
    "workspace_capabilities": READ,
    "workspace_checkout_ref": READ,
    "workspace_files_list": READ,
    "workspace_files_stat": READ,
    "workspace_files_read": READ,
    "workspace_files_write": WRITE,
    "workspace_files_create": WRITE,
    "workspace_files_delete": WRITE,
    "workspace_files_rename": WRITE,
    "workspace_trust_get": READ,
    "workspace_trust_set": WRITE,
}

SCOPES = tuple(
    ScopeRegistryEntry(scope=scope, **{"class": "user"}, owner="repository-manager")
    for scope in (READ, WRITE, EXEC)
)

_NATURAL = ("_list", "_get", "_capabilities", "_checkout_ref", "_stat", "_read")


def _descriptor(name: str, scope: str) -> OperationDescriptor:
    mutates = scope != READ
    natural = name.endswith(_NATURAL) or name.endswith("trust_set")
    return OperationDescriptor(
        scope=scope,
        stability="stable",
        idempotency="natural" if natural else "key-required",
        replay_class="mutation" if mutates else "read",
        audited=mutates,
        mutates=mutates,
    )


def _output_model(name: str) -> type[BaseModel] | None:
    """The record a tool returns, when its method is annotated with one."""
    method = getattr(WorkspaceApi, name.removeprefix("workspace_"))
    hint = typing.get_type_hints(method).get("return")
    return hint if isinstance(hint, type) and issubclass(hint, BaseModel) else None


#: Extra tool metadata by tool name: the ingest source of the workspace facts.
_EXTRA_META: dict[str, dict[str, Any]] = {facts.FACTS_TOOL: facts.workspace_source()}

#: Tools a service principal calls; every other tool requires an acting user.
_SERVICE_TOOLS = frozenset({facts.FACTS_TOOL})


def _decorate(name: str, tool: Any) -> None:
    """Require an acting user (a service tool: a service principal), add the tool's extra metadata and set its record schema."""
    tool.meta = {
        **(tool.meta or {}),
        ACTOR_REQUIRED_META: name not in _SERVICE_TOOLS,
        **_EXTRA_META.get(name, {}),
    }
    model = _output_model(name)
    if model is not None:
        tool.output_schema = model.model_json_schema()


def _declare(context: RegistrationContext) -> None:
    """Every tool requires an acting user, declares its scope and its closed output record.

    The SDK builds an output schema only for plain JSON hints, so the record schema is
    set here; the ``x-secret-bearing`` fields of a record (file content, the fence
    token) are what the redaction middleware keeps out of logs and traces.
    """
    server: Any = context.server
    tools = registered_tools(server)
    for name, tool in tools.items():
        _decorate(name, tool)
    register_operation_descriptors(
        server,
        {name: _descriptor(name, TOOL_SCOPES[name]) for name in tools},
        SCOPES,
    )
    channels.declare_all(server)


connector = Connector(
    instructions=(
        "Workspace host: files, trust and processes of a developer workspace, "
        "served for one tenant at one location."
    ),
    api=WorkspaceApi,
    get_client=get_client,
    tool_prefix="workspace",
    extra_registrations=(_declare,),
)
