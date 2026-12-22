"""Serve each action of a legacy action-routed tool as its own typed MCP tool.

A registrar written for the condensed surface (``action`` plus parameters) is run
against a scratch server. Every action it declares becomes a tool named
``<prefix>_<action>`` that keeps the registrar's typed parameters, dependency
injection and confirmation gates, so the connector serves one tool per operation
and no ``action`` argument. The actions and their effects come from the
registrar's own declaration (:func:`repository_manager.tool_effects.action_effects`),
never from the wording of a name or a description.
"""

from __future__ import annotations

import inspect
import typing
from collections.abc import Callable, Iterable
from typing import Any

from fastmcp import FastMCP
from pydantic.fields import FieldInfo
from scion_sdk.config import setting
from scion_sdk.mcp.destructive import (
    CONFIRM_PARAMETER,
    declared_destructive_actions,
    destructive_operation,
)
from scion_sdk.mcp.tool_surface import registered_tools

from repository_manager.tool_effects import (
    omitted_parameters,
    reply_of,
    served_actions,
    written_actions,
)


def _actions(name: str, tool: Any) -> tuple[str, ...]:
    """The declared actions of a routed tool; a tool without them is refused."""
    actions = served_actions(tool.fn)
    if not actions:
        raise ValueError(f"routed tool {name!r} declares no action effects")
    return actions


def _annotations(
    action: str, declared: Any, *, destructive: bool, read: bool
) -> dict[str, Any]:
    return {
        "title": action.replace("_", " ").title(),
        "readOnlyHint": read,
        "destructiveHint": destructive,
        "idempotentHint": read,
        "openWorldHint": getattr(declared, "open_world_hint", None) or False,
    }


def _type_hints(fn: Callable[..., Any]) -> dict[str, Any]:
    try:
        return typing.get_type_hints(fn, include_extras=True)
    except Exception:  # unresolved forward references: keep the raw annotations
        return dict(getattr(fn, "__annotations__", {}))


def _default(parameter: inspect.Parameter) -> Any:
    """The value a parameter takes when the served tool does not offer it."""
    value = parameter.default
    return value.get_default() if isinstance(value, FieldInfo) else value


def _split_parameters(
    fn: Callable[..., Any], hints: dict[str, Any], action: str, destructive: bool
) -> tuple[list[inspect.Parameter], dict[str, Any]]:
    """The parameters the tool of ``action`` offers, and the values of the others."""
    unused = omitted_parameters(fn, action)
    if not destructive:
        unused |= {CONFIRM_PARAMETER}
    offered = dict(inspect.signature(fn).parameters)
    offered.pop("action")
    defaults = {name: _default(offered.pop(name)) for name in unused & set(offered)}
    parameters = [
        p.replace(annotation=hints.get(name, p.annotation))
        for name, p in offered.items()
    ]
    return parameters, defaults


def _wrapper(tool: Any, action: str, destructive: bool) -> Callable[..., Any]:
    fn = tool.fn
    signature = inspect.signature(fn)
    hints = _type_hints(fn)
    parameters, defaults = _split_parameters(fn, hints, action, destructive)

    async def call(**kwargs: Any) -> Any:
        return await fn(action=action, **defaults, **kwargs)

    reply = reply_of(fn, action, hints.get("return", signature.return_annotation))
    call.__dict__["__signature__"] = signature.replace(
        parameters=parameters,
        return_annotation=reply,
    )
    call.__annotations__ = {p.name: p.annotation for p in parameters}
    call.__annotations__["return"] = reply
    call.__name__ = action
    call.__doc__ = fn.__doc__
    return destructive_operation(call) if destructive else call


def register_split_action_tools(
    mcp: Any,
    registry: Iterable[tuple[str, str, Callable[[Any], Any]]],
    *,
    prefixes: dict[str, str] | None = None,
) -> list[str]:
    """Run each enabled ``(tag, toggle, registrar)`` and serve its tools per action.

    ``prefixes`` maps an action-routed tool name to the prefix of its per-action
    tools (default: the tool name). Tools without an ``action`` argument are
    registered unchanged. Returns the tags that registered.
    """
    scratch = FastMCP("action-split")
    tags = [
        tag
        for tag, toggle, registrar in registry
        if _run_registrar(scratch, toggle, registrar, tag)
    ]
    for name, tool in registered_tools(scratch).items():
        if not _is_action_tool(tool):
            mcp.add_tool(tool)
            continue
        _serve_actions(mcp, name, tool, (prefixes or {}).get(name, name))
    return tags


def _run_registrar(
    scratch: Any, toggle: str, registrar: Callable[[Any], Any], tag: str
) -> bool:
    if not setting(toggle, True):
        return False
    registrar(scratch)
    return True


def _is_action_tool(tool: Any) -> bool:
    return "action" in (tool.parameters or {}).get("properties", {})


def _serve_actions(mcp: Any, name: str, tool: Any, prefix: str) -> None:
    declared = declared_destructive_actions(tool.fn)
    for action in _actions(name, tool):
        destructive = action in declared
        mcp.tool(
            name=f"{prefix}_{action}",
            description=f"{action.replace('_', ' ').capitalize()} ({name}). "
            + (tool.description or ""),
            tags=set(tool.tags or set()) | {"operation", "granular"},
            annotations=_annotations(
                action,
                tool.annotations,
                destructive=destructive,
                read=action not in declared | written_actions(tool.fn),
            ),
        )(_wrapper(tool, action, destructive))
