"""Reflection-only view of ``Git`` for per-operation MCP tool registration.

``register_tool_surface`` builds one tool per public client method from the method
signatures. Several ``Git`` methods carry keyword-only private parameters
(``_pinned``, ``_boundary_assertion``, ``_directory_fd`` ...) that hold live handles
and callables a tool schema cannot describe. The facade class repeats each public
method with those private parameters removed; tool calls run on the ``ServedGit``
returned by the client factory, which bounds ``git_action``.

The facade also carries the effect of each operation: the methods in
:data:`READ_OPERATIONS` are served as reads, those in :data:`WRITE_OPERATIONS`
as ordinary writes, and every other method is declared destructive and asks for
confirmation. A method nobody classified therefore always asks first.
"""

from __future__ import annotations

import inspect
import typing
from typing import Any

from scion_sdk.mcp.destructive import destructive_operation

from repository_manager.repository_manager import Git
from repository_manager.served_git import ServedGit

#: The ``Git`` operations that only read.
READ_OPERATIONS = frozenset(
    {
        "discover_projects",
        "generate_markdown_summary",
        "get_consolidated_skill_paths",
        "get_project_map",
        "get_readme",
        "get_workspace_projects",
        "list_branches",
    }
)

#: The ``Git`` operations that stage or commit locally: nothing is lost or sent.
WRITE_OPERATIONS = frozenset(
    {
        "add_project",
        "add_projects",
        "commit_code_project",
        "commit_code_projects",
        "commit_project",
        "commit_projects",
    }
)

#: The operations served without a confirmation.
UNCONFIRMED = READ_OPERATIONS | WRITE_OPERATIONS

#: Methods that only set up the ``Git`` object they are called on. Every tool
#: call builds its own ``Git``, so serving them would report a change that is
#: gone when the call returns.
INSTANCE_SETUP = frozenset({"load_projects_from_yaml", "set_threads"})


def _with_effect(name: str, stub: Any) -> Any:
    """The stub with its declared effect: read, ordinary write or destructive."""
    if name in READ_OPERATIONS:
        stub.__dict__["__http_method__"] = "GET"
    return stub if name in UNCONFIRMED else destructive_operation(stub)


def _stub(name: str, method: Any) -> Any:
    signature = inspect.signature(method)
    try:
        hints = typing.get_type_hints(method)
    except Exception:  # unresolved forward references: keep the raw annotations
        hints = dict(getattr(method, "__annotations__", {}))
    parameters = [
        parameter.replace(annotation=hints.get(parameter.name, parameter.annotation))
        for parameter in signature.parameters.values()
        if not parameter.name.startswith("_") or parameter.name == "self"
    ]

    def stub(self: Any, *args: Any, **kwargs: Any) -> Any:
        return getattr(self, name)(*args, **kwargs)

    stub.__name__ = name
    stub.__doc__ = method.__doc__
    stub.__dict__["__signature__"] = signature.replace(
        parameters=parameters,
        return_annotation=hints.get("return", signature.return_annotation),
    )
    stub.__annotations__ = {
        p.name: p.annotation for p in parameters if p.name != "self"
    } | {"return": hints.get("return", signature.return_annotation)}
    return _with_effect(name, stub)


#: The operations a client gets in another form than this package's own callers.
SERVED_FORMS = {"git_action": ServedGit.git_action}


def operations_facade(cls: type, name: str = "GitOperations") -> type:
    """``cls``'s public operations: no private parameters, a declared effect."""
    members = {
        method_name: _stub(method_name, SERVED_FORMS.get(method_name, method))
        for method_name, method in inspect.getmembers(cls, inspect.isfunction)
        if not method_name.startswith("_") and method_name not in INSTANCE_SETUP
    }
    return type(name, (), members | {"__module__": __name__})


#: The operations of ``Git`` as the connector serves them.
GitOperations = operations_facade(Git)
