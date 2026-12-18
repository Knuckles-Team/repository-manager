"""The environment settings of one host (one tenant at one location)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

MIB = 1024 * 1024
LOCATIONS = ("local", "remote", "container", "cloud")
Location = Literal["local", "remote", "container", "cloud"]


def _int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name, "").strip()
    return int(raw) if raw else default


def _default_state_dir(env: Mapping[str, str]) -> Path:
    base = env.get("XDG_STATE_HOME") or str(
        Path(env.get("HOME", ".")) / ".local" / "state"
    )
    return Path(base) / "glebe-connector"


@dataclass(frozen=True)
class Settings:
    """Every deployment variable of the host; a deployment varies only these."""

    tenant: str
    location: Location
    state_dir: Path
    idle_s: int = 1800
    watch_queue: int = 10000
    text_max: int = 10 * MIB
    hard_max: int = 100 * MIB
    chunk: int = MIB
    sniff: int = 8192
    lease_ttl_s: int = 3600
    manager_url: str = ""
    max_terminals: int = 8
    terminal_retain_s: int = 300
    terminal_detach_ttl_s: int = 1800

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Read the settings; the tenant is required because one host serves one tenant."""
        env = os.environ if env is None else env
        tenant = env.get("WORKSPACE_TENANT", "").strip()
        if not tenant:
            raise ValueError("WORKSPACE_TENANT names the one tenant this host serves")
        location = env.get("WORKSPACE_LOCATION", "local").strip() or "local"
        if location not in LOCATIONS:
            raise ValueError(
                f"WORKSPACE_LOCATION must be one of {', '.join(LOCATIONS)}"
            )
        state = env.get("WORKSPACE_STATE_DIR", "").strip()
        return cls(
            tenant=tenant,
            location=cast("Location", location),
            state_dir=Path(state) if state else _default_state_dir(env),
            idle_s=_int(env, "WORKSPACE_IDLE_S", 1800),
            watch_queue=_int(env, "WORKSPACE_WATCH_QUEUE", 10000),
            text_max=_int(env, "WORKSPACE_TEXT_MAX", 10 * MIB),
            hard_max=_int(env, "WORKSPACE_HARD_MAX", 100 * MIB),
            chunk=_int(env, "WORKSPACE_CHUNK", MIB),
            sniff=_int(env, "WORKSPACE_SNIFF", 8192),
            lease_ttl_s=_int(env, "WORKSPACE_LEASE_TTL_S", 3600),
            manager_url=env.get("WORKSPACE_MANAGER_URL", "").strip(),
            max_terminals=_int(env, "WORKSPACE_MAX_TERMINALS", 8),
            terminal_retain_s=_int(env, "WORKSPACE_TERMINAL_RETAIN_S", 300),
            terminal_detach_ttl_s=_int(env, "WORKSPACE_TERMINAL_DETACH_TTL_S", 1800),
        )
