"""Credential-shaped paths: the editor withholds a hinted file from the assistant."""

from __future__ import annotations

from fnmatch import fnmatchcase

PATTERNS = (".env*", "*.pem", "*.key", "id_*")


def is_secret_path(name: str) -> bool:
    """True when the base name of ``name`` matches a credential pattern."""
    base = name.rsplit("/", 1)[-1]
    return any(fnmatchcase(base, pattern) for pattern in PATTERNS)
