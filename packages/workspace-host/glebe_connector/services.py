"""The shared services of one host: settings, stores, the checkout port and the credential provider."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from scion_sdk.credentials.provider import CredentialProvider

from glebe_connector.checkout import CheckoutPort, LeaseKeeper, McpCheckoutTransport
from glebe_connector.idempotency import IdempotencyStore
from glebe_connector.secrets import default_provider
from glebe_connector.settings import Settings
from glebe_connector.store import Database, TrustStore, WorkspaceStore


def machine_id() -> str:
    """The machine id of the host, or an empty string when it has none."""
    for name in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        try:
            return Path(name).read_text().strip()
        except OSError:
            continue
    return ""


def host_identity(location: str, machine: str | None = None) -> str:
    """SHA-256 of the machine id and the location name; a clone of the disk changes it."""
    raw = f"{machine_id() if machine is None else machine}:{location}"
    return hashlib.sha256(raw.encode()).hexdigest()


@dataclass
class Services:
    """Everything a call needs; built once at start and passed explicitly."""

    settings: Settings
    database: Database
    workspaces: WorkspaceStore
    trusts: TrustStore
    idempotency: IdempotencyStore
    port: CheckoutPort
    provider: CredentialProvider
    host_id: str
    leases: LeaseKeeper
    host_env: Mapping[str, str] = field(default_factory=dict, repr=False)

    @property
    def locks_dir(self) -> Path:
        return self.settings.state_dir / "locks"

    @classmethod
    def build(
        cls,
        settings: Settings,
        port: CheckoutPort | None = None,
        provider: CredentialProvider | None = None,
        host_env: Mapping[str, str] | None = None,
        machine: str | None = None,
    ) -> Services:
        """Open the state directory and wire the stores; the manager port defaults to MCP."""
        database = Database(settings.state_dir)
        if port is None:
            port = CheckoutPort(McpCheckoutTransport(settings.manager_url))
        return cls(
            settings=settings,
            database=database,
            workspaces=WorkspaceStore(database),
            trusts=TrustStore(database),
            idempotency=IdempotencyStore(database),
            port=port,
            provider=provider or default_provider(),
            host_id=host_identity(settings.location, machine),
            leases=LeaseKeeper(port, max(settings.lease_ttl_s / 3, 1.0)),
            host_env=dict(os.environ if host_env is None else host_env),
        )
