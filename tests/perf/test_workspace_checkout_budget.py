"""RM-GOVERNANCE-R040.1 and R040.2 budgets on the reference host."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

import pytest

from repository_manager.workspace_checkout import AllocateRequest
from repository_manager.workspace_vcs import WorkspaceVcs
from tests import workspace_fixtures as fx
from tests.perf import budget_support as bs

pytestmark = pytest.mark.perf


def _request(branch: str, key: str) -> AllocateRequest:
    return AllocateRequest("acme", "alice", "proj", branch, "main", "local", 600, key)


# spec: RM-GOVERNANCE-R040.1
def test_allocate_and_release_meet_budget(tmp_path: Path) -> None:
    repo = fx.make_repository(tmp_path)
    service = fx.make_service(tmp_path, repo)
    runs = 20
    for n in range(runs):
        fx.git(f"branch lane-{n}", repo)
    start = bs.peak_kib()
    allocate: list[float] = []
    release: list[float] = []
    for n in range(runs):
        held: dict[str, Any] = {}

        def lease(n: int = n, held: dict[str, Any] = held) -> None:
            held.update(service.allocate(_request(f"lane-{n}", f"k{n}")))

        def end(held: dict[str, Any] = held) -> None:
            service.release(held["checkout_id"], held["fence_token"])

        allocate.append(bs.timed(lease))
        release.append(bs.timed(end))
    assert bs.p95(allocate) <= 0.300, allocate
    assert bs.peak_growth_mib(start) <= 64
    assert bs.p95(release) <= 0.500, release


# spec: RM-GOVERNANCE-R040.1
def test_a_fresh_checkout_of_5000_files_meets_budget(tmp_path: Path) -> None:
    files = {f"d{n // 100}/f{n}.txt": f"{n}\n" for n in range(5000)}
    repo = tmp_path / "workspace" / "proj"
    repo.mkdir(parents=True)
    fx.git("init -q -b main", repo)
    fx.git("config user.email t@t.io", repo)
    fx.git("config user.name t", repo)
    for name, text in files.items():
        (repo / name).parent.mkdir(exist_ok=True)
        (repo / name).write_text(text)
    fx.git("add -A", repo)
    fx.git("commit -q -m init", repo)
    service = fx.make_service(tmp_path, repo)
    samples = [
        bs.timed(partial(service.allocate, _request(f"fresh-{n}", f"f{n}")))
        for n in range(5)
    ]
    assert bs.p95(samples) <= 3.0, samples


def _edit(lease: dict[str, Any], names: list[str], every: int = 4) -> None:
    for name in names:
        path = Path(lease["path"]) / name
        lines = path.read_text().splitlines(keepends=True)
        for index in range(0, 40, every):
            lines[index] = f"changed {index}\n"
        path.write_text("".join(lines))


def _big_checkout(
    tmp_path: Path, branch: str
) -> tuple[WorkspaceVcs, dict[str, Any], list[str]]:
    names = {f"f{n}.txt": "".join(f"l{k}\n" for k in range(40)) for n in range(500)}
    service = fx.make_service(tmp_path, fx.make_repository(tmp_path, names))
    return (
        WorkspaceVcs(service),
        service.allocate(_request(branch, branch)),
        list(names),
    )


# spec: RM-GOVERNANCE-R040.2
def test_vcs_status_and_stage_meet_budget(tmp_path: Path) -> None:
    vcs, lease, names = _big_checkout(tmp_path, "big")
    who = (lease["checkout_id"], lease["fence_token"])
    _edit(lease, names)
    vcs.status(*who)
    start = bs.peak_kib()
    status_times = [bs.timed(partial(vcs.status, *who)) for _ in range(5)]
    hunks = [h["id"] for f in vcs.status(*who)["files"] for h in f["hunks"]]
    assert len(hunks) == 5000
    assert bs.p95(status_times) <= 0.400, status_times
    assert bs.peak_growth_mib(start) <= 96


# spec: RM-GOVERNANCE-R040.2
def test_staging_50_hunks_meets_budget(tmp_path: Path) -> None:
    vcs, lease, names = _big_checkout(tmp_path, "small")
    who = (lease["checkout_id"], lease["fence_token"])
    _edit(lease, names[:5], every=4)
    hunks = [h["id"] for f in vcs.status(*who)["files"] for h in f["hunks"]]
    assert len(hunks) == 50
    vcs.stage_hunks(*who, hunk_ids=hunks)
    vcs.unstage_hunks(*who, hunk_ids=hunks)
    times = []
    for _ in range(5):
        times.append(bs.timed(partial(vcs.stage_hunks, *who, hunk_ids=hunks)))
        vcs.unstage_hunks(*who, hunk_ids=hunks)
    assert bs.p95(times) <= 0.100, times
