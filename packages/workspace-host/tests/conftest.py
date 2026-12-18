"""Fixtures: a host in a temporary directory with an acting user bound."""

from __future__ import annotations

import pytest
from glebe_connector import lifecycle
from glebe_connector.api_client import WorkspaceApi
from glebe_connector.models import TrustEvent
from scion_sdk.identity import use_actor
from support import hosts


@pytest.fixture(autouse=True)
def _clean_hooks():
    lifecycle.clear_stop_hooks()
    yield
    lifecycle.clear_stop_hooks()


@pytest.fixture
def host(tmp_path):
    """``(services, manager)`` for one tenant."""
    services, manager = hosts.make_services(tmp_path)
    yield services, manager
    for leased in services.leases.active():
        services.leases.stop(leased)


@pytest.fixture
def api(host):
    services, _ = host
    with use_actor(hosts.human()):
        yield WorkspaceApi(services)


@pytest.fixture
def workspace(api):
    """An opened, Ready workspace (Untrusted)."""
    return hosts.open_workspace(api)


@pytest.fixture
def trusted(api, workspace):
    """The same workspace after a Grant."""
    api.trust_set(workspace.id, TrustEvent.GRANT.value)
    return api.get(workspace.id)


@pytest.fixture
def root(host, workspace):
    """The checkout directory of ``workspace``."""
    services, _ = host
    from pathlib import Path

    return Path(services.workspaces.get(workspace.id, hosts.TENANT).root)


@pytest.fixture
def channels(host, tmp_path, trusted):
    """A channel host over the trusted workspace; its terminals end at teardown."""
    from support import terminals

    services, _ = host
    channel_host = terminals.make_host(services, tmp_path)
    yield channel_host
    terminals.settle(channel_host, trusted.id)
