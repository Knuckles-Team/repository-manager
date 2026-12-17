"""The acting user and the per-call client factory."""

from __future__ import annotations

import functools
import logging

from scion_sdk.identity import ActorContext, ActorType, current_actor

from glebe_connector import tenancy, trust
from glebe_connector.errors import WORKSPACE_FORBIDDEN, Refusal
from glebe_connector.services import Services
from glebe_connector.settings import Settings

_LOG = logging.getLogger(__name__)


def acting_user(settings: Settings) -> ActorContext:
    """The authenticated human of the call, in this host's tenant.

    Raises:
        Refusal: ``WORKSPACE_FORBIDDEN`` with no acting user; ``WORKSPACE_NOT_FOUND``
            for a user of another tenant.
    """
    actor = current_actor()
    if not actor.authenticated or actor.actor_type is not ActorType.HUMAN:
        raise Refusal(WORKSPACE_FORBIDDEN, "this tool requires an acting user")
    tenancy.require_tenant(settings, actor)
    return actor


def service_reader(settings: Settings) -> ActorContext:
    """The authenticated service principal of a facts read, in this host's tenant.

    Raises:
        Refusal: ``WORKSPACE_FORBIDDEN`` unless the caller is an authenticated
            service or system principal; ``WORKSPACE_NOT_FOUND`` for another tenant.
    """
    actor = current_actor()
    allowed = {ActorType.AUTOMATED_SERVICE, ActorType.SYSTEM}
    if not actor.authenticated or actor.actor_type not in allowed:
        raise Refusal(WORKSPACE_FORBIDDEN, "this read requires a service principal")
    tenancy.require_tenant(settings, actor)
    return actor


def start(services: Services) -> Services:
    """Start-up checks: identity, trust against the host identity, running leases."""
    tenancy.check_identity(services.settings)
    trust.host_changed(services)
    from glebe_connector.models import State

    for record in services.workspaces.list(services.settings.tenant):
        if record.state is State.READY and record.checkout_id:
            services.leases.start(record.id, record.checkout_id, record.fence_token)
    _LOG.info("workspace host started tenant=%s", services.settings.tenant)
    return services


@functools.lru_cache(maxsize=1)
def get_client() -> object:
    """The one API of this process, built from the environment on first use."""
    from glebe_connector.api_client import WorkspaceApi

    return WorkspaceApi(start(Services.build(Settings.from_env())))
