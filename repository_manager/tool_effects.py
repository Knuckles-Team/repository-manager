"""The declared effect of every served tool: a read, or a confirmed change.

An action-routed registrar names the actions that only read; every other action
of its action set changes something and is served destructive with a
confirmation. An action nobody classified is therefore never served as a read.
A tool that is one operation declares itself with :func:`confirmed_operation`
when it changes something, and with :data:`READ` when it does not.

The declaration and the guard are the SDK's
(:mod:`scion_sdk.mcp.destructive`); this module only applies them.
"""

from __future__ import annotations

import functools
import inspect
import typing
from collections.abc import Callable, Iterable, Mapping
from typing import Annotated, Any

from fastmcp import Context
from mcp.types import ToolAnnotations
from pydantic import Field
from scion_sdk.mcp.destructive import (
    CONFIRM_PARAMETER,
    destructive_actions,
    destructive_operation,
    guard_destructive,
)

__all__ = [
    "CONFIRM_DESCRIPTION",
    "DESTRUCTIVE",
    "READ",
    "action_effects",
    "confirmed_operation",
    "omitted_parameters",
    "reply_of",
    "served_actions",
]

CONFIRM_DESCRIPTION = (
    "Explicit confirmation of an action that changes something, for clients "
    "that cannot be asked to approve it."
)

READ = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True
)
DESTRUCTIVE = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=False
)

_ACTIONS = "__repository_manager_actions__"
_REPLIES = "__repository_manager_replies__"
_ONLY = "__repository_manager_only__"


def action_effects(
    actions: Iterable[str],
    *,
    reads: Iterable[str],
    replies: Mapping[str, Any] | None = None,
    only: Mapping[str, Iterable[str]] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Declare the action set of a routed tool and which of its actions read.

    Every action outside ``reads`` asks for confirmation before the tool
    function runs, so the tool function takes ``confirm`` and ``ctx``.
    ``replies`` names the answer model of an action whose answer is more precise
    than the return type the routed function shares between its actions.
    ``only`` names, per parameter, the actions that use it; the other actions
    are served without it. A ``dry_run`` argument waives the owner's approval,
    so it must never be offered by an action that ignores it.
    """
    declared = tuple(actions)
    read = frozenset(reads)
    limited = {name: frozenset(users) for name, users in (only or {}).items()}
    named = read.union(replies or {}, *limited.values())
    unknown = sorted(named - set(declared))
    if unknown:
        raise ValueError(f"the declaration names unknown actions: {unknown}")
    changing = tuple(action for action in declared if action not in read)

    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        missing = {CONFIRM_PARAMETER, "ctx"} - set(inspect.signature(fn).parameters)
        if changing and missing:
            raise ValueError(f"{fn.__name__} needs the parameters {sorted(missing)}")
        served = destructive_actions(*changing)(fn) if changing else fn
        setattr(served, _ACTIONS, declared)
        setattr(served, _REPLIES, dict(replies or {}))
        setattr(served, _ONLY, limited)
        return served

    return decorate


def served_actions(fn: Callable[..., Any]) -> tuple[str, ...]:
    """The action set a routed tool function declared, in declaration order."""
    return tuple(getattr(fn, _ACTIONS, ()))


def omitted_parameters(fn: Callable[..., Any], action: str) -> frozenset[str]:
    """The parameters of a routed tool that ``action`` does not use."""
    limited = getattr(fn, _ONLY, {})
    return frozenset(name for name, users in limited.items() if action not in users)


def reply_of(fn: Callable[..., Any], action: str, default: Any) -> Any:
    """The declared answer model of one action, else ``default``."""
    return getattr(fn, _REPLIES, {}).get(action, default)


def _hints(fn: Callable[..., Any]) -> dict[str, Any]:
    return typing.get_type_hints(fn, include_extras=True)


def confirmed_operation(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Serve one changing operation: declared destructive, confirmed first.

    The served function gains the standard ``confirm`` argument and the MCP
    context; the wrapped function never sees either.
    """
    signature = inspect.signature(fn)
    hints = _hints(fn)

    @functools.wraps(fn)
    async def guarded(*args: Any, **kwargs: Any) -> Any:
        ctx = kwargs.pop("ctx", None)
        confirm = kwargs.pop(CONFIRM_PARAMETER, False) is True
        arguments = dict(signature.bind_partial(*args, **kwargs).arguments)
        refused = await guard_destructive(ctx, fn.__name__, arguments, confirm=confirm)
        if refused is not None:
            return refused
        return await fn(*args, **kwargs)

    added = {
        CONFIRM_PARAMETER: (
            Annotated[bool, Field(description=CONFIRM_DESCRIPTION)],
            False,
        ),
        "ctx": (Context | None, None),
    }
    parameters = [
        p.replace(annotation=hints.get(p.name, p.annotation))
        for p in signature.parameters.values()
    ] + [
        inspect.Parameter(
            name,
            inspect.Parameter.KEYWORD_ONLY,
            default=default,
            annotation=annotation,
        )
        for name, (annotation, default) in added.items()
    ]
    guarded.__dict__["__signature__"] = signature.replace(
        parameters=parameters,
        return_annotation=hints.get("return", signature.return_annotation),
    )
    guarded.__annotations__ = hints | {name: a for name, (a, _) in added.items()}
    return destructive_operation(guarded)
