"""The local SQLite store: the workspace table, the trust table and the idempotency table."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from glebe_connector.errors import (
    WORKSPACE_NOT_FOUND,
    WORKSPACE_STATE_ILLEGAL,
    Refusal,
)
from glebe_connector.models import (
    SCHEMA_VERSION,
    StoredWorkspace,
    Trust,
    TrustRecord,
)

_SCHEMA = (
    "create table if not exists workspace("
    "id text primary key, tenant text, state text, rev integer, body text)",
    "create table if not exists trust("
    "principal text, repository text, location text, state text, host_id text,"
    " rev integer, primary key(principal, repository, location))",
    "create table if not exists idempotency("
    "key text, op text, params_digest text, result text, expires_at real,"
    " primary key(key, op))",
)


class Database:
    """One SQLite file under the state directory, owner-only."""

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = self.state_dir / "state.db"
        fresh = not self.path.exists()
        with self.connect() as db:
            for statement in _SCHEMA:
                db.execute(statement)
        if fresh:
            os.chmod(self.path, 0o600)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """One short transaction; the connection closes on exit."""
        with closing(
            sqlite3.connect(self.path, timeout=30, isolation_level=None)
        ) as db:
            db.execute("pragma journal_mode=wal")
            db.execute("begin immediate")
            try:
                yield db
            except BaseException:
                db.execute("rollback")
                raise
            db.execute("commit")


class WorkspaceStore:
    """Workspace records, one row per workspace, body as JSON."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def save(self, record: StoredWorkspace) -> StoredWorkspace:
        """Write the record with the next ``rev``; a stale ``rev`` refuses."""
        with self.database.connect() as db:
            row = db.execute(
                "select rev from workspace where id=?", (record.id,)
            ).fetchone()
            if row is not None and row[0] != record.rev:
                raise Refusal(WORKSPACE_STATE_ILLEGAL, "the workspace record changed")
            saved = record.model_copy(update={"rev": record.rev + 1})
            db.execute(
                "insert or replace into workspace(id, tenant, state, rev, body)"
                " values (?, ?, ?, ?, ?)",
                (
                    saved.id,
                    saved.tenant,
                    saved.state.value,
                    saved.rev,
                    saved.model_dump_json(exclude={"trust"}),
                ),
            )
        return saved

    def get(self, workspace_id: str, tenant: str) -> StoredWorkspace:
        """The stored record; an unknown id and another tenant's id answer alike."""
        with self.database.connect() as db:
            row = db.execute(
                "select body from workspace where id=? and tenant=?",
                (workspace_id, tenant),
            ).fetchone()
        if row is None:
            raise Refusal(WORKSPACE_NOT_FOUND, "no such workspace")
        return StoredWorkspace.model_validate_json(row[0])

    def list(self, tenant: str) -> list[StoredWorkspace]:
        """Every record of the tenant in id order."""
        with self.database.connect() as db:
            rows = db.execute(
                "select body from workspace where tenant=? order by id", (tenant,)
            ).fetchall()
        return [StoredWorkspace.model_validate_json(row[0]) for row in rows]


class TrustStore:
    """Trust records keyed by principal, repository and location."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def get(self, principal: str, repository: str, location: str) -> TrustRecord:
        """The stored record; a missing record reads Untrusted."""
        with self.database.connect() as db:
            row = db.execute(
                "select state, host_id, rev from trust"
                " where principal=? and repository=? and location=?",
                (principal, repository, location),
            ).fetchone()
        if row is None:
            return TrustRecord(
                principal=principal, repository=repository, location=location
            )
        return TrustRecord(
            principal=principal,
            repository=repository,
            location=location,
            state=Trust(row[0]),
            host_id=row[1],
            rev=row[2],
        )

    def save(self, record: TrustRecord) -> TrustRecord:
        """Write the record with the next ``rev``."""
        saved = record.model_copy(
            update={"rev": record.rev + 1, "schema_version": SCHEMA_VERSION}
        )
        with self.database.connect() as db:
            db.execute(
                "insert or replace into trust(principal, repository, location,"
                " state, host_id, rev) values (?, ?, ?, ?, ?, ?)",
                (
                    saved.principal,
                    saved.repository,
                    saved.location,
                    saved.state.value,
                    saved.host_id,
                    saved.rev,
                ),
            )
        return saved

    def trusted_at(self, location: str) -> list[TrustRecord]:
        """Every Trusted record at the location."""
        with self.database.connect() as db:
            rows = db.execute(
                "select principal, repository, state, host_id, rev from trust"
                " where location=? and state=?",
                (location, Trust.TRUSTED.value),
            ).fetchall()
        return [
            TrustRecord(
                principal=r[0],
                repository=r[1],
                location=location,
                state=Trust(r[2]),
                host_id=r[3],
                rev=r[4],
            )
            for r in rows
        ]
