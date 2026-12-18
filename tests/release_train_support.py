"""Builders shared by the release train tests."""

from __future__ import annotations

from repository_manager.release_train.declared import PYTHON, Need, Package


def pkg(name: str, version: str, *needs: str, repo: str | None = None) -> Package:
    """A python package; each need is ``name`` or ``name>=x`` (runtime), or ``extra:name>=x`` (optional)."""
    parsed = []
    for raw in needs:
        kind = "runtime"
        if raw.startswith("extra:"):
            kind, raw = "optional", raw[len("extra:") :]
        if raw.startswith("dev:"):
            kind, raw = "dev", raw[len("dev:") :]
        for i, ch in enumerate(raw):
            if ch in "<>=!~":
                parsed.append(Need(raw[:i], raw[i:], kind))
                break
        else:
            parsed.append(Need(raw, "", kind))
    return Package(PYTHON, name, version, repo or f"connectors/{name}", tuple(parsed))
