"""RM-IDENTITY-R007: quarantined staging with backup refs before any ref update.

:func:`stage_and_update` takes the verified old -> new ref mapping of one
repository and applies it in four phases through the injected
:class:`~repository_manager.history_identity.discovery.GitRunner`:

1. write the object map as a content-addressed file (immutable);
2. create collision-safe backup refs holding every old value (never deleted
   by this module);
3. stage the rewritten values under a quarantine namespace and verify each is
   a reachable object;
4. apply every real ref in one ``update-ref --stdin`` transaction that
   expects each old value.

A failure in phases 1-3 removes only the quarantine refs; the real refs are
untouched. A failure in phase 4 leaves the transaction unapplied (git applies
the batch atomically), so the old refs stand and the backups remain.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from repository_manager.history_identity.discovery import GitCommandError, GitRunner

BACKUP_ROOT = "refs/backup/identity"
QUARANTINE_ROOT = "refs/quarantine/identity"


class TransactionError(RuntimeError):
    """The ref transaction did not apply; the old refs stand."""


@dataclass(frozen=True)
class RefUpdate:
    """One ref moving from ``old_sha`` to ``new_sha``."""

    ref: str
    old_sha: str
    new_sha: str


@dataclass(frozen=True)
class TransactionReceipt:
    """What a completed transaction left behind."""

    token: str
    backup_namespace: str
    object_map_path: str
    updated: tuple[str, ...]


def _suffix(ref: str) -> str:
    return ref[len("refs/") :] if ref.startswith("refs/") else ref


def _write_object_map(
    map_dir: Path, updates: tuple[RefUpdate, ...]
) -> tuple[str, Path]:
    payload = {u.ref: {"old": u.old_sha, "new": u.new_sha} for u in updates}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(blob).hexdigest()
    map_dir.mkdir(parents=True, exist_ok=True)
    target = map_dir / f"{digest}.json"
    if not target.exists():
        scratch = map_dir / f".{digest}.tmp"
        scratch.write_bytes(blob)
        scratch.replace(target)
    return digest, target


def _batch(
    verb: str, namespace: str, updates: tuple[RefUpdate, ...], *, new: bool
) -> str:
    lines = [
        f"{verb} {namespace}/{_suffix(u.ref)} {u.new_sha if new else u.old_sha}"
        for u in updates
    ]
    return "\n".join(lines) + "\n"


def _remove_quarantine(
    repo: Path, runner: GitRunner, namespace: str, updates: tuple[RefUpdate, ...]
) -> None:
    for update in updates:
        ref = f"{namespace}/{_suffix(update.ref)}"
        try:
            runner.run(repo, ("update-ref", "-d", ref))
        except GitCommandError:
            continue


def _verify_quarantine(
    repo: Path, runner: GitRunner, namespace: str, updates: tuple[RefUpdate, ...]
) -> None:
    for update in updates:
        ref = f"{namespace}/{_suffix(update.ref)}"
        resolved = runner.run(repo, ("rev-parse", "--verify", ref)).strip()
        if resolved != update.new_sha:
            raise TransactionError(f"quarantine ref {ref} resolves to {resolved}")
        runner.run(repo, ("cat-file", "-e", update.new_sha))


def _final_batch(updates: tuple[RefUpdate, ...]) -> str:
    lines = ["start"]
    lines += [f"update {u.ref} {u.new_sha} {u.old_sha}" for u in updates]
    lines += ["prepare", "commit"]
    return "\n".join(lines) + "\n"


def stage_and_update(
    repo: Path,
    updates: tuple[RefUpdate, ...],
    *,
    runner: GitRunner,
    map_dir: Path,
) -> TransactionReceipt:
    """Back up, stage in quarantine, verify, then update every ref atomically."""
    if not updates:
        raise TransactionError("no ref updates to apply")
    digest, map_path = _write_object_map(map_dir, updates)
    token = digest[:16]
    backup_ns = f"{BACKUP_ROOT}/{token}"
    quarantine_ns = f"{QUARANTINE_ROOT}/{token}"
    try:
        # `create` refuses an existing ref, so a backup is never overwritten.
        runner.run_input(
            repo,
            ("update-ref", "--stdin"),
            _batch("create", backup_ns, updates, new=False),
        )
    except GitCommandError as exc:
        raise TransactionError(f"backup refs could not be created: {exc}") from exc
    try:
        runner.run_input(
            repo,
            ("update-ref", "--stdin"),
            _batch("create", quarantine_ns, updates, new=True),
        )
        _verify_quarantine(repo, runner, quarantine_ns, updates)
        runner.run_input(repo, ("update-ref", "--stdin"), _final_batch(updates))
    except (GitCommandError, TransactionError) as exc:
        _remove_quarantine(repo, runner, quarantine_ns, updates)
        raise TransactionError(
            f"ref update not applied, old refs stand: {exc}"
        ) from exc
    _remove_quarantine(repo, runner, quarantine_ns, updates)
    return TransactionReceipt(
        token=token,
        backup_namespace=backup_ns,
        object_map_path=str(map_path),
        updated=tuple(u.ref for u in updates),
    )
