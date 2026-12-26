"""The declared effect of every served tool: read, ordinary write or confirmed change.

An action-routed registrar names the actions that only read, and those that are
ordinary writes: they lease a worktree, open a branch, stage or commit locally,
and lose no work. Every other action of its action set is served destructive with
a confirmation. An action nobody classified therefore always asks first.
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
    "WRITE",
    "action_effects",
    "confirmed_operation",
    "omitted_parameters",
    "reply_of",
    "served_actions",
    "written_actions",
]

CONFIRM_DESCRIPTION = (
    "Explicit confirmation of an action that changes something, for clients "
    "that cannot be asked to approve it."
)

READ = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True
)
WRITE = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=False
)
DESTRUCTIVE = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=False
)

_ACTIONS = "__repository_manager_actions__"
_REPLIES = "__repository_manager_replies__"
_ONLY = "__repository_manager_only__"
_WRITES = "__repository_manager_writes__"


def _refuse_wrong_names(names: Iterable[str], problem: str) -> None:
    if found := sorted(names):
        raise ValueError(f"{problem}: {found}")


def action_effects(
    actions: Iterable[str],
    *,
    reads: Iterable[str],
    writes: Iterable[str] = (),
    replies: Mapping[str, Any] | None = None,
    only: Mapping[str, Iterable[str]] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Declare the action set of a routed tool and which of its actions read or write.

    Every action outside ``reads`` and ``writes`` asks for confirmation before the tool
    function runs, so the tool function takes ``confirm`` and ``ctx``.
    ``replies`` names the answer model of an action whose answer is more precise
    than the return type the routed function shares between its actions.
    ``only`` names, per parameter, the actions that use it; the other actions
    are served without it. A ``dry_run`` argument waives the owner's approval,
    so it must never be offered by an action that ignores it.
    """
    declared = tuple(actions)
    read, written = frozenset(reads), frozenset(writes)
    limited = {name: frozenset(users) for name, users in (only or {}).items()}
    named = read.union(written, replies or {}, *limited.values())
    _refuse_wrong_names(named - set(declared), "the declaration names unknown actions")
    _refuse_wrong_names(read & written, "an action has one effect")
    changing = tuple(action for action in declared if action not in read | written)

    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        missing = {CONFIRM_PARAMETER, "ctx"} - set(inspect.signature(fn).parameters)
        if changing and missing:
            raise ValueError(f"{fn.__name__} needs the parameters {sorted(missing)}")
        served = destructive_actions(*changing)(fn) if changing else fn
        setattr(served, _ACTIONS, declared)
        setattr(served, _WRITES, written)
        setattr(served, _REPLIES, dict(replies or {}))
        setattr(served, _ONLY, limited)
        return served

    return decorate


def served_actions(fn: Callable[..., Any]) -> tuple[str, ...]:
    """The action set a routed tool function declared, in declaration order."""
    return tuple(getattr(fn, _ACTIONS, ()))


def written_actions(fn: Callable[..., Any]) -> frozenset[str]:
    """The actions of a routed tool that are ordinary writes."""
    return frozenset(getattr(fn, _WRITES, ()))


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
