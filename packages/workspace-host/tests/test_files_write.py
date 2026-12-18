"""Atomic writes with a revision precondition."""

from __future__ import annotations

import hashlib
import os
import threading

from glebe_connector import files
from glebe_connector.errors import (
    FILE_CONFLICT,
    FILE_NOT_FOUND,
    PATH_ESCAPE,
    FileConflict,
    Refusal,
)
from support import hosts


# spec: RM-WORKSPACE-HOST-R002.2
def a_write_replaces_the_file_atomically(api, workspace, root):
    first = api.files_write(workspace.id, "src.txt", "one", "none", "w-1")
    assert first.rev == hashlib.sha256(b"one").hexdigest() and first.size == 3
    os.chmod(root / "src.txt", 0o640)
    second = api.files_write(workspace.id, "src.txt", "two!", first.rev, "w-2")
    assert (root / "src.txt").read_text() == "two!"
    assert second.rev == api.files_read(workspace.id, "src.txt").rev
    assert (root / "src.txt").stat().st_mode & 0o777 == 0o640
    assert [p.name for p in root.iterdir()] == ["src.txt"]
    again = api.files_write(workspace.id, "src.txt", "two!", first.rev, "w-2")
    assert again == second  # the retried key replays the first result


# spec: RM-WORKSPACE-HOST-R002.2
def a_stale_revision_is_refused_with_the_current_rev(api, workspace, root):
    first = api.files_write(workspace.id, "a.txt", "one", "none", "w-1")
    api.files_write(workspace.id, "a.txt", "two", first.rev, "w-2")
    current = hashlib.sha256(b"two").hexdigest()
    try:
        api.files_write(workspace.id, "a.txt", "three", first.rev, "w-3")
    except FileConflict as conflict:
        assert conflict.code == FILE_CONFLICT and conflict.current_rev == current
        assert current in str(conflict)
    else:
        raise AssertionError("a stale revision must refuse")
    assert (root / "a.txt").read_text() == "two"
    assert (
        hosts.refusal_code(
            lambda: api.files_write(workspace.id, "a.txt", "x", "none", "w-4")
        )
        == FILE_CONFLICT
    )
    assert (
        hosts.refusal_code(
            lambda: api.files_write(workspace.id, "gone.txt", "x", "a" * 64, "w-5")
        )
        == FILE_NOT_FOUND
    )
    assert (
        hosts.refusal_code(
            lambda: api.files_write(workspace.id, "a.txt", "y", "none", "w-2")
        )
        == FILE_CONFLICT
    )


# spec: RM-WORKSPACE-HOST-R002.2
def two_writers_with_one_base_one_wins(host, api, workspace, root):
    services, _ = host
    base = api.files_write(workspace.id, "race.txt", "base", "none", "w-0").rev
    outcomes: list[str] = []
    gate = threading.Barrier(8)

    def writer(number: int) -> None:
        gate.wait()
        try:
            files.write_atomic(
                str(root),
                services.settings,
                services.locks_dir / "race",
                "race.txt",
                f"writer {number}".encode(),
                base,
            )
            outcomes.append("won")
        except Refusal as refusal:
            outcomes.append(refusal.code)

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(outcomes) == ["FILE_CONFLICT"] * 7 + ["won"]
    assert (root / "race.txt").read_text().startswith("writer ")


# spec: RM-WORKSPACE-HOST-R002.2
def a_crash_leaves_no_partial_file(host, api, workspace, root, monkeypatch):
    first = api.files_write(workspace.id, "keep.txt", "original", "none", "w-1")

    def boom(_fd: int) -> None:
        raise OSError("disk went away")

    monkeypatch.setattr(files.os, "fsync", boom)
    try:
        api.files_write(workspace.id, "keep.txt", "replacement", first.rev, "w-2")
    except OSError:
        pass
    else:
        raise AssertionError("the injected failure must surface")
    monkeypatch.undo()
    assert (root / "keep.txt").read_text() == "original"
    assert sorted(p.name for p in root.iterdir()) == ["keep.txt"]
    assert (
        hosts.refusal_code(
            lambda: files.write_atomic(
                str(root), host[0].settings, host[0].locks_dir, "x/../../y", b"", "none"
            )
        )
        == PATH_ESCAPE
    )


# spec: RM-GOVERNANCE-R041.2
def test_every_file_write_checks_the_lease_first_and_a_lapsed_lease_refuses(
    host, api, workspace, root
):
    from glebe_connector.errors import WORKSPACE_STATE_ILLEGAL, Refusal

    _, manager = host
    before = len(manager.actions())
    api.files_write(workspace.id, "lease.txt", "one", "none", "lw-1")
    assert manager.actions()[before:] == ["heartbeat"]
    api.files_create(workspace.id, "made.txt", "lw-2")
    api.files_rename(workspace.id, "made.txt", "moved.txt", "lw-3")
    api.files_delete(workspace.id, "moved.txt", "lw-4")
    assert manager.actions()[before:].count("heartbeat") == 4
    manager.failure = RuntimeError("WORKSPACE_STATE_ILLEGAL: the lease is expired")
    for call in (
        lambda: api.files_write(workspace.id, "lease.txt", "two", "none", "lw-5"),
        lambda: api.files_create(workspace.id, "other.txt", "lw-6"),
        lambda: api.files_delete(workspace.id, "lease.txt", "lw-7"),
        lambda: api.files_rename(workspace.id, "lease.txt", "x.txt", "lw-8"),
    ):
        try:
            call()
        except Refusal as refusal:
            assert refusal.code == WORKSPACE_STATE_ILLEGAL
        else:
            raise AssertionError("a lapsed lease must refuse the write")
    assert (root / "lease.txt").read_text() == "one"
    assert not (root / "other.txt").exists()
