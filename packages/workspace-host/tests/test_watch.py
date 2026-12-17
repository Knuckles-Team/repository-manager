"""The watch channel: listed directories only, coalesced, ignored paths dropped, overflow rescan."""

from __future__ import annotations

import asyncio

from glebe_connector import watch
from glebe_connector.errors import CHANNEL_LIMIT, PATH_ESCAPE
from support import hosts, watching
from watchfiles import Change


# spec: RM-WORKSPACE-HOST-R003.1
async def only_listed_directories_are_watched(root):
    (root / "a").mkdir()
    (root / "b").mkdir()
    (root / "a" / "nested").mkdir()
    collector = watching.Collector(watching.make_session(root, ["a"]))
    await collector.start(root / "a")
    (root / "b" / "other.txt").write_text("x")
    (root / "a" / "nested" / "deep.txt").write_text("x")
    (root / "top.txt").write_text("x")
    (root / "a" / "listed.txt").write_text("x")
    await collector.wait_for(
        lambda events: any(e.path == "a/listed.txt" for e in events)
    )
    await asyncio.sleep(0.4)
    await collector.stop()
    paths = {e.path for e in collector.events}
    assert "a/listed.txt" in paths
    assert not {p for p in paths if p.startswith("b") or p == "top.txt" or "deep" in p}
    assert (
        hosts.refusal_code(lambda: watching.make_session(root, ["../x"])) == PATH_ESCAPE
    )
    assert (
        hosts.refusal_code(
            lambda: watching.make_session(root, [f"d{n}" for n in range(257)])
        )
        == CHANNEL_LIMIT
    )
    assert list(watching.make_session(root, ["a"]).directories) == ["a"]


# spec: RM-WORKSPACE-HOST-R003.1
async def a_burst_coalesces_to_one_event_per_path_within_50_ms(root):
    (root / "a").mkdir()
    collector = watching.Collector(watching.make_session(root, ["a"]))
    await collector.start(root / "a")
    with open(root / "a" / "burst.txt", "w") as handle:
        for number in range(50):
            handle.write(f"line {number}\n")
            handle.flush()
    await collector.wait_for(
        lambda events: any(e.path == "a/burst.txt" for e in events)
    )
    await asyncio.sleep(0.5)
    await collector.stop()
    mine = [e for e in collector.events if e.path == "a/burst.txt"]
    assert len(mine) == 1 and mine[0].kind == "created"
    assert [e.seq for e in collector.events] == sorted(
        {e.seq for e in collector.events}
    )


# spec: RM-WORKSPACE-HOST-R003.1
def coalescing_keeps_one_kind_per_path(tmp_path):
    present = tmp_path / "present.txt"
    present.write_text("x")
    gone = tmp_path / "gone.txt"
    batch = {
        (Change.added, str(present)),
        (Change.modified, str(present)),
        (Change.added, str(gone)),
        (Change.deleted, str(gone)),
    }
    assert watch.coalesce(batch) == [("deleted", str(gone)), ("created", str(present))]
    assert watch.coalesce({(Change.modified, str(present))}) == [
        ("modified", str(present))
    ]


# spec: RM-WORKSPACE-HOST-R003.1
async def ignored_paths_produce_no_event(root):
    (root / "a").mkdir()
    (root / ".gitignore").write_text("*.log\nbuild/\n")
    (root / ".ignore").write_text("scratch.txt\n")
    (root / "a" / "build").mkdir()
    collector = watching.Collector(watching.make_session(root, ["a"]))
    await collector.start(root / "a")
    for name in ("noise.log", "scratch.txt", "build"):
        (root / "a" / name).write_text("x") if name != "build" else None
    (root / "a" / "kept.txt").write_text("x")
    await collector.wait_for(lambda events: any(e.path == "a/kept.txt" for e in events))
    await asyncio.sleep(0.4)
    await collector.stop()
    assert {e.path for e in collector.events} == {"a/kept.txt"}


# spec: RM-WORKSPACE-HOST-R003.2
async def an_overflow_emits_one_rescan_per_directory(root):
    (root / "a").mkdir()
    (root / "b").mkdir()
    (root / "a" / "seed.txt").write_text("seed")
    session = watching.make_session(root, ["a", "b"], queue=5)
    collector = watching.Collector(session)
    await collector.start(root / "a")
    for number in range(12):
        (root / ("a" if number % 2 else "b") / f"f{number}.txt").write_text("x")
    await collector.wait_for(
        lambda events: sum(e.kind == "rescan" for e in events) >= 2
    )
    await asyncio.sleep(0.3)
    await collector.stop()
    kinds = [e.kind for e in collector.events]
    assert kinds.count("overflow") == 1 and kinds.count("rescan") == 2
    assert kinds[0] == "overflow" and "created" not in kinds
    rescans = {e.path: e.digest for e in collector.events if e.kind == "rescan"}
    assert set(rescans) == {"a", "b"}
    expected = watching.listing_digest(root / "a", {"seed.txt": b"seed"}, default=b"x")
    assert rescans["a"] == expected


# spec: RM-WORKSPACE-HOST-R003.2
def a_resume_after_expiry_rescans(root):
    (root / "a").mkdir()
    (root / "b").mkdir()
    session = watching.make_session(root, ["a", "b"], ring=4)
    first = [session._event("created", f"a/f{n}") for n in range(3)]
    assert [e.seq for e in session.resume(first[0].seq)] == [2, 3]
    assert session.resume(3) == []
    for number in range(6):
        session._event("modified", f"a/g{number}")
    expired = session.resume(first[0].seq)
    assert [e.kind for e in expired] == ["rescan", "rescan"]
    assert {e.path for e in expired} == {"a", "b"}
    assert [e.kind for e in session.resume(session._seq - 1)] == ["rescan"]


# spec: RM-WORKSPACE-HOST-R003.1
async def a_rename_arrives_as_deleted_and_created(root):
    (root / "a").mkdir()
    (root / "a" / "old.txt").write_text("x")
    collector = watching.Collector(watching.make_session(root, ["a"]))
    await collector.start(root / "a")
    (root / "a" / "old.txt").rename(root / "a" / "new.txt")
    await collector.wait_for(lambda events: len({e.path for e in events}) >= 2)
    await asyncio.sleep(0.3)
    await collector.stop()
    kinds = {e.path: e.kind for e in collector.events}
    assert kinds == {"a/old.txt": "deleted", "a/new.txt": "created"}
