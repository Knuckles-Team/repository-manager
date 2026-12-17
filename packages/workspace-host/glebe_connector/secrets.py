"""Secrets by reference: names and schemes are kept, values live in a child environment only."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from fnmatch import fnmatchcase

from scion_sdk.credentials.provider import CredentialProvider
from scion_sdk.credentials.references import (
    SecretReferenceError,
    parse_secret_reference,
)
from scion_sdk.credentials.resolution import default_credential_resolver

from glebe_connector.errors import (
    REFERENCE_UNRESOLVED,
    WORKSPACE_FORBIDDEN,
    Refusal,
)
from glebe_connector.models import SecretRefView, StoredWorkspace

CONNECTOR = "glebe-connector"
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")

#: The forge and release credential families that never reach a child process.
FORBIDDEN_ENV: tuple[str, ...] = (
    "GH_TOKEN*",
    "GITHUB_TOKEN*",
    "GITLAB_TOKEN*",
    "GITEA_TOKEN*",
    "PYPI_TOKEN*",
    "UV_PUBLISH_TOKEN*",
    "TWINE_PASSWORD*",
    "NPM_TOKEN*",
    "CARGO_REGISTRY_TOKEN*",
    "HOMEBREW_GITHUB_API_TOKEN*",
    "*_RELEASE_KEY",
)


def is_forbidden(name: str) -> bool:
    """True when ``name`` is on the forge or release credential deny list."""
    upper = name.upper()
    return any(fnmatchcase(upper, pattern) for pattern in FORBIDDEN_ENV)


class ResolvedEnv(Mapping[str, str]):
    """Resolved secret values for one start; every text and pickle form holds names only."""

    def __init__(self, values: Mapping[str, str]) -> None:
        self._values = dict(values)

    def __getitem__(self, name: str) -> str:
        return self._values[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return f"ResolvedEnv(<redacted>, names={sorted(self._values)})"

    def __str__(self) -> str:
        return "<redacted>"

    def __reduce__(self) -> tuple[type, tuple[dict[str, str]]]:
        return (ResolvedEnv, ({name: "<redacted>" for name in self._values},))


def validate_refs(
    refs: Mapping[str, str],
) -> tuple[dict[str, str], list[SecretRefView]]:
    """Check each ``name -> reference`` pair; return the targets and the served views.

    Raises:
        Refusal: ``WORKSPACE_FORBIDDEN`` for a name on the deny list;
            ``REFERENCE_UNRESOLVED`` for a malformed name or reference.
            No message holds a reference path or a value.
    """
    targets: dict[str, str] = {}
    views: list[SecretRefView] = []
    for name, reference in refs.items():
        if not _NAME.match(name):
            raise Refusal(REFERENCE_UNRESOLVED, "a reference name is invalid")
        if is_forbidden(name):
            raise Refusal(
                WORKSPACE_FORBIDDEN, f"{name} is a forge or release credential name"
            )
        try:
            parsed = parse_secret_reference(reference)
        except SecretReferenceError:
            raise Refusal(
                REFERENCE_UNRESOLVED, f"the reference for {name} is invalid"
            ) from None
        targets[name] = reference
        views.append(SecretRefView(name=name, scheme=parsed.scheme))
    return targets, views


def default_provider() -> CredentialProvider:
    """The provider scoped to this connector's identity."""
    return CredentialProvider(default_credential_resolver(), CONNECTOR)


def resolve_env(
    workspace: StoredWorkspace,
    provider: CredentialProvider,
    names: tuple[str, ...] | None = None,
) -> ResolvedEnv:
    """Resolve the workspace references (all, or the named subset) into one opaque set.

    Raises:
        Refusal: ``REFERENCE_UNRESOLVED`` naming the variable, never a value.
    """
    chosen = (
        workspace.secret_targets
        if names is None
        else {
            name: workspace.secret_targets[name]
            for name in names
            if name in workspace.secret_targets
        }
    )
    values: dict[str, str] = {}
    for name, reference in chosen.items():
        try:
            values[name] = provider.get_secret(parse_secret_reference(reference))
        except Exception:
            raise Refusal(
                REFERENCE_UNRESOLVED, f"the reference for {name} did not resolve"
            ) from None
    return ResolvedEnv(values)
