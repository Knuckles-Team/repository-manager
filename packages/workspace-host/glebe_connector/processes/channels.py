"""The channel kinds of the process family, declared and served through the SDK runtime.

``declare_all`` puts each kind in the handshake. ``ChannelHost`` is the runtime the
host's wire calls: it owns the SDK ``ChannelServer`` and the terminal manager, and it
is the only path to the terminal manager. The SDK runtime is synchronous and in memory;
the wire that carries frames and the one-use ticket belongs to the door.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from scion_sdk.channel.session import ChannelServer, ChannelSession, SessionState
from scion_sdk.channel.spec import ChannelSpec, OpenParam, declare_channel

from glebe_connector import lifecycle
from glebe_connector.processes import identity as who
from glebe_connector.processes.terminal import ShellCatalog, Terminal, TerminalManager
from glebe_connector.services import Services

EXEC = "workspace:exec"

TERMINAL_SPEC = ChannelSpec(
    kind="terminal",
    direction="both",
    framing="binary",
    max_message_bytes=65536,
    resumable=True,
    replay_bytes=1_048_576,
    idle_timeout_s=3600,
    secret_bearing=True,
    required_scope=EXEC,
    open_params=(
        OpenParam(name="workspace_id", type="string", max_length=128),
        OpenParam(name="terminal_id", type="string", required=False, max_length=128),
        OpenParam(name="shell_id", type="string", required=False, max_length=64),
        OpenParam(name="cols", type="integer", required=False, minimum=1, maximum=1000),
        OpenParam(name="rows", type="integer", required=False, minimum=1, maximum=1000),
    ),
)
SPECS: tuple[ChannelSpec, ...] = (TERMINAL_SPEC,)


def declare_all(server: Any) -> None:
    """Declare every kind the connector serves; the scope registry must be registered first."""
    for spec in SPECS:
        declare_channel(server, spec)


class TerminalHandler:
    """The SDK handler of the ``terminal`` kind."""

    def __init__(self, manager: TerminalManager) -> None:
        self.manager = manager
        self.bound: dict[str, Terminal] = {}

    def admit(self, session: ChannelSession, params: Mapping[str, Any]) -> None:
        """Bind the new session to a new terminal, or to the one the open parameters name."""
        identity = who.Identity(session.principal, session.tenant)
        terminal_id = str(params.get("terminal_id") or "")
        if terminal_id:
            terminal = self.manager.attach(identity, terminal_id, session, start=False)
        else:
            terminal = self.manager.open(
                identity,
                str(params["workspace_id"]),
                session,
                str(params.get("shell_id") or ""),
                int(params.get("cols", 80)),
                int(params.get("rows", 24)),
            )
        self.bound[session.session_id] = terminal

    def on_message(self, session: ChannelSession, seq: int, payload: Any) -> None:
        """Hand one client frame to its terminal."""
        self.manager.handle_frame(self.bound[session.session_id], bytes(payload))

    def on_close(self, session: ChannelSession) -> None:
        """The channel session closed: the client is gone, the terminal lives on."""
        terminal = self.bound.pop(session.session_id, None)
        if terminal is not None:
            self.manager.detach(terminal)


class ChannelHost:
    """The runtime the host's wire drives: open, resume, lose a connection, tick."""

    def __init__(
        self, services: Services, clock: Any = None, shells: ShellCatalog | None = None
    ) -> None:
        self.services = services
        self.terminals = TerminalManager(services, shells=shells)
        self.handler = TerminalHandler(self.terminals)
        kwargs = {} if clock is None else {"clock": clock}
        self.server = ChannelServer(SPECS, {"terminal": self.handler}, **kwargs)
        lifecycle.register_stop_hook(self.terminals.on_workspace_stopped)

    def open(
        self, kind: str, principal: str, tenant: str, params: Mapping[str, Any]
    ) -> tuple[ChannelSession, Terminal]:
        """Open a ``terminal`` channel; the open parameters name the workspace and, to reattach, the terminal."""
        session = self.server.open(kind, principal, tenant, params)
        terminal = self.handler.bound[session.session_id]
        self.terminals.activate(
            terminal
        )  # the replay, and output that arrived while the session was opening
        return session, terminal

    def open_terminal(
        self,
        principal: str,
        tenant: str,
        workspace_id: str,
        terminal_id: str = "",
        shell_id: str = "",
        cols: int = 80,
        rows: int = 24,
    ) -> tuple[ChannelSession, Terminal]:
        """Open a ``terminal`` channel for a new shell, or for ``terminal_id`` when it is given."""
        params: dict[str, Any] = {
            "workspace_id": workspace_id,
            "cols": cols,
            "rows": rows,
        }
        if terminal_id:
            params["terminal_id"] = terminal_id
        if shell_id:
            params["shell_id"] = shell_id
        return self.open("terminal", principal, tenant, params)

    def connection_lost(self, session: ChannelSession) -> None:
        """The wire dropped: the session detaches and so does the terminal."""
        session.connection_lost()
        terminal = self.handler.bound.get(session.session_id)
        if terminal is not None:
            self.terminals.detach(terminal)

    def resume(
        self,
        session_id: str,
        principal: str,
        tenant: str,
        from_seq: int,
        params: Mapping[str, Any] | None = None,
    ) -> tuple[ChannelSession, list[Any]]:
        """Resume a session; the terminal continues from its delivery cursor."""
        session, frames = self.server.resume(
            session_id, principal, tenant, from_seq, params
        )
        terminal = self.handler.bound.get(session_id)
        if terminal is not None and session.state is SessionState.OPEN:
            self.terminals.attach(
                who.Identity(principal, tenant),
                terminal.terminal_id,
                session,
                replay=False,
            )
        return session, frames

    def tick(self) -> dict[str, list[Any]]:
        """Apply time to sessions and terminals; returns the heartbeats due."""
        self.terminals.tick()
        return self.server.tick()
