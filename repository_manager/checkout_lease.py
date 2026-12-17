"""The checkout lease: one explicit state machine per leased workspace checkout.

A lease is allocated, kept alive by heartbeats, released clean or released with work
still at risk (retained), and ends released or expired. The state is a stored datum,
never a boolean or a timestamp read back as one: the deadline only decides *when* the
``EXPIRE`` event fires. ``lease_transition`` is the one transition function; every
guard and every write goes through it, and a pair it does not know is a typed refusal.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from enum import StrEnum

from repository_manager.workspace_refusal import WORKSPACE_STATE_ILLEGAL, WorkspaceRefusal


class LeaseState(StrEnum):
    """The closed set of lease states."""

    ABSENT = "absent"
    LEASED = "leased"
    RETAINED = "retained"
    EXPIRED = "expired"
    RELEASED = "released"


class LeaseEvent(StrEnum):
    """The closed set of lease events."""

    ALLOCATE = "allocate"
    HEARTBEAT = "heartbeat"
    RELEASE_CLEAN = "release_clean"
    RELEASE_DIRTY = "release_dirty"
    EXPIRE = "expire"


#: A lease starts absent; a released or expired lease takes no further event.
INITIAL = LeaseState.ABSENT
TERMINALS = (LeaseState.RELEASED, LeaseState.EXPIRED)

EDGES: dict[tuple[LeaseState, LeaseEvent], LeaseState] = {
    (LeaseState.ABSENT, LeaseEvent.ALLOCATE): LeaseState.LEASED,
    (LeaseState.LEASED, LeaseEvent.HEARTBEAT): LeaseState.LEASED,
    (LeaseState.LEASED, LeaseEvent.RELEASE_CLEAN): LeaseState.RELEASED,
    (LeaseState.LEASED, LeaseEvent.RELEASE_DIRTY): LeaseState.RETAINED,
    (LeaseState.LEASED, LeaseEvent.EXPIRE): LeaseState.EXPIRED,
    (LeaseState.RETAINED, LeaseEvent.HEARTBEAT): LeaseState.LEASED,
    (LeaseState.RETAINED, LeaseEvent.RELEASE_CLEAN): LeaseState.RELEASED,
    (LeaseState.RETAINED, LeaseEvent.RELEASE_DIRTY): LeaseState.RETAINED,
    (LeaseState.RETAINED, LeaseEvent.EXPIRE): LeaseState.EXPIRED,
}


#: The condition that must hold for an event to fire, by event; the machine in the ontology names the same guards.
GUARDS: dict[LeaseEvent, str] = {
    LeaseEvent.HEARTBEAT: "FenceMatches",
    LeaseEvent.RELEASE_CLEAN: "NothingToLose",
    LeaseEvent.RELEASE_DIRTY: "WorkAtRisk",
    LeaseEvent.EXPIRE: "DeadlinePassed",
}


def lease_transition(state: LeaseState, event: LeaseEvent) -> LeaseState:
    """The next lease state of ``state`` under ``event``; any other pair refuses."""
    try:
        return EDGES[(LeaseState(state), LeaseEvent(event))]
    except KeyError:
        raise WorkspaceRefusal(
            WORKSPACE_STATE_ILLEGAL, f"a {state} lease does not accept {event}"
        ) from None


class LeaseLedger:
    """The stored lease state of every checkout, one row each, in one SQLite file."""

    def __init__(self, path: str) -> None:
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with closing(self._open()) as connection, connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS lease "
                "(checkout_id TEXT PRIMARY KEY, state TEXT NOT NULL, rev INTEGER NOT NULL)"
            )

    def _open(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    def get(self, checkout_id: str) -> LeaseState:
        """The stored state of a checkout; a checkout never leased is absent."""
        with closing(self._open()) as connection:
            row = connection.execute(
                "SELECT state FROM lease WHERE checkout_id = ?", (checkout_id,)
            ).fetchone()
        return INITIAL if row is None else LeaseState(row[0])

    def guard(self, checkout_id: str, event: LeaseEvent) -> LeaseState:
        """The state ``event`` would reach, or the refusal; nothing is written."""
        return lease_transition(self.get(checkout_id), event)

    def apply(self, checkout_id: str, event: LeaseEvent) -> LeaseState:
        """Apply ``event`` in one transaction and store the state it reaches."""
        with closing(self._open()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    "SELECT state, rev FROM lease WHERE checkout_id = ?", (checkout_id,)
                ).fetchone()
                current = INITIAL if row is None else LeaseState(row[0])
                target = lease_transition(current, event)
                connection.execute(
                    "INSERT INTO lease (checkout_id, state, rev) VALUES (?, ?, 1) "
                    "ON CONFLICT(checkout_id) DO UPDATE SET state = excluded.state, rev = rev + 1",
                    (checkout_id, target.value),
                )
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise
        return target
