"""Idempotency keys kept for 600 seconds in the local store."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from typing import Any

from glebe_connector.errors import Refusal
from glebe_connector.store import Database

TTL_S = 600
MAX_KEY = 128


def digest(params: dict[str, Any]) -> str:
    """The SHA-256 of the canonical parameters; content is passed already hashed."""
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


class IdempotencyStore:
    """Replay a result for a repeated key; refuse a key reused with other parameters."""

    def __init__(
        self, database: Database, clock: Callable[[], float] = time.time
    ) -> None:
        self.database = database
        self.clock = clock

    def run(
        self,
        key: str,
        op: str,
        params_digest: str,
        call: Callable[[], str],
        reused: Callable[[], Refusal],
    ) -> str:
        """Return the stored result for a live key, else run ``call`` and keep its result.

        ``call`` returns the result as JSON text. The check and the first run are
        serialized by the store transaction only for the lookup; two concurrent
        first runs with one key both run ``call`` and the later store wins, which
        is why file calls hold their own per-file lock inside ``call``.
        """
        if not key or len(key) > MAX_KEY:
            raise ValueError(f"idempotency_key must hold 1 to {MAX_KEY} characters")
        now = self.clock()
        with self.database.connect() as db:
            db.execute("delete from idempotency where expires_at <= ?", (now,))
            row = db.execute(
                "select params_digest, result from idempotency where key=? and op=?",
                (key, op),
            ).fetchone()
        if row is not None:
            if row[0] != params_digest:
                raise reused()
            return row[1]
        result = call()
        with self.database.connect() as db:
            db.execute(
                "insert or replace into idempotency(key, op, params_digest, result,"
                " expires_at) values (?, ?, ?, ?, ?)",
                (key, op, params_digest, result, now + TTL_S),
            )
        return result
