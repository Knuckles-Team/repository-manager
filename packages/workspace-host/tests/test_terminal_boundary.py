"""The process family opens no listener of its own and imports no forbidden package."""

from __future__ import annotations

from pathlib import Path

import glebe_connector
from support import imports, served, terminals
from support.terminals import DATA

PACKAGE = Path(glebe_connector.__file__).parent
FORBIDDEN = {
    "agent_utilities",
    "arbora",
    "epistemic_graph",
    "fastapi",
    "flask",
    "aiohttp",
    "uvicorn",
    "starlette",
}


# spec: RM-WORKSPACE-PROCESSES-R006.2
def test_no_extra_listener_and_no_forbidden_import(channels, trusted):
    before = served.listening_ports()
    session, _, wire = terminals.open_terminal(channels, trusted)
    terminals.send(session, 1, DATA, b"ping")
    assert wire.wait_for(b"ping")
    assert served.listening_ports() == before
    found = {
        module
        for module in FORBIDDEN
        if imports.offenders(PACKAGE / "processes", module)
    }
    assert found == set()
