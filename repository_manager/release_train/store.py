"""The train record on disk: one JSON file per train under the XDG state directory, written atomically."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from repository_manager.release_train.machine import _readable
from repository_manager.release_train.refusal import Refusal


def state_dir() -> Path:
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "repository-manager" / "release-trains"


def path_of(train_id: str, root: Path | None = None) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", train_id):
        raise Refusal("TRAIN_RECORD_UNREADABLE", f"{train_id!r} is not a train id")
    return (root or state_dir()) / f"{train_id}.json"


def load(path: Path) -> dict[str, Any]:
    try:
        return _readable(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        raise Refusal("TRAIN_RECORD_UNREADABLE", f"{path} cannot be read") from None


def save(path: Path, record: dict[str, Any]) -> None:
    """Atomic write: a reader sees the old record or the new one, never half of one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".train-record.")
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        stream.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)
