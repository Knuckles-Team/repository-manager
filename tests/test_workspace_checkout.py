"""RM-GOVERNANCE-R040.1: allocate, lease and release a workspace checkout."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from repository_manager.workspace_checkout import (
    AllocateRequest,
    WorkspaceCheckouts,
    fence_digest,
)
from repository_manager.workspace_refusal import WorkspaceRefusal
from tests import workspace_fixtures as fx

pytestmark = pytest.mark.spec("RM-GOVERNANCE-R040.1")


def _request(**over: Any) -> AllocateRequest:
    return replace(
        AllocateRequest(
            tenant="acme",
            principal="alice",
            repository="proj",
            branch="feat/x",
            base="main",
            location="local",
            lease_ttl_s=600,
            idempotency_key="key-1",
        ),
        **over,
    )


def _code(call) -> str:
    try:
        call()
    except WorkspaceRefusal as refusal:
        return refusal.code
    raise AssertionError("the call must refuse")


@pytest.fixture
def service(tmp_path: Path) -> WorkspaceCheckouts:
    return fx.make_service(tmp_path, fx.make_repository(tmp_path))


def test_allocate_conflict_stale_fence_and_release_containment(
    service: WorkspaceCheckouts, tmp_path: Path
) -> None:
    first = service.allocate(_request())
    assert set(first) == {
        "checkout_id",
        "path",
        "branch",
        "fence_token",
        "lease_expires_at",
        "checkout",
    }
    tenant_root = os.path.realpath(tmp_path / "tenants" / "acme")
    assert (
        os.path.commonpath((tenant_root, os.path.realpath(first["path"])))
        == tenant_root
    )
    assert (Path(first["path"]) / "a.txt").read_text().startswith("one")

    # a repeat with the same key returns the same record
    assert service.allocate(_request()) == first
    # another lane on the same branch is a typed conflict and changes nothing stored
    before = service.registry.list_records()
    assert (
        _code(lambda: service.allocate(_request(principal="bob", idempotency_key="k2")))
        == "WORKSPACE_STATE_ILLEGAL"
    )
    assert service.registry.list_records() == before

    # a wrong fence token is forbidden; an unknown id is not found; a foreign tenant is not found
    assert (
        _code(lambda: service.heartbeat(first["checkout_id"], "stale"))
        == "WORKSPACE_FORBIDDEN"
    )
    assert (
        _code(lambda: service.heartbeat("no-such-id", first["fence_token"]))
        == "WORKSPACE_NOT_FOUND"
    )
    assert (
        _code(
            lambda: service.heartbeat(
                first["checkout_id"], first["fence_token"], "other"
            )
        )
        == "WORKSPACE_NOT_FOUND"
    )
    renewed = service.heartbeat(first["checkout_id"], first["fence_token"], "acme")
    assert renewed["lease_expires_at"] >= first["lease_expires_at"]

    # a dirty checkout stays with its work and names a recovery anchor
    (Path(first["path"]) / "a.txt").write_text("changed\n")
    kept = service.release(first["checkout_id"], first["fence_token"])
    assert kept["removed"] is False and kept["recovery_anchor"]
    assert (Path(first["path"]) / "a.txt").read_text() == "changed\n"

    # a clean, merged checkout is removed with its own directory only
    other = service.allocate(_request(branch="feat/y", idempotency_key="key-2"))
    done = service.release(other["checkout_id"], other["fence_token"])
    assert done["removed"] is True
    assert not Path(other["path"]).exists()
    assert Path(first["path"]).exists()


def test_allocate_refuses_location_ttl_tenant_and_quota(
    service: WorkspaceCheckouts, tmp_path: Path
) -> None:
    assert (
        _code(lambda: service.allocate(_request(location="cloud")))
        == "WORKSPACE_LOCATION_UNREACHABLE"
    )
    assert _code(lambda: service.allocate(_request(tenant="../evil"))) == "PATH_ESCAPE"
    assert (
        _code(lambda: service.allocate(_request(lease_ttl_s=5))) == "INVALID_ARGUMENT"
    )
    assert (
        _code(lambda: service.allocate(_request(idempotency_key="k" * 129)))
        == "INVALID_ARGUMENT"
    )
    assert service.registry.list_records() == ()


def test_the_fence_token_is_logged_only_as_eight_hex_characters() -> None:
    digest = fence_digest("secret-token")
    assert len(digest) == 8 and int(digest, 16) >= 0 and "secret" not in digest


@pytest.mark.spec("RM-GOVERNANCE-R040")
def test_checkout_edit_commit_and_release_end_to_end(tmp_path: Path) -> None:
    from repository_manager.workspace_vcs import WorkspaceVcs

    service = fx.make_service(tmp_path, fx.make_repository(tmp_path))
    lease = service.allocate(_request(branch="feat/e2e", idempotency_key="e2e"))
    vcs = fx.make_vcs(service, gate=["true"])
    who = (lease["checkout_id"], lease["fence_token"])
    (Path(lease["path"]) / "a.txt").write_text("one\nTWO\nthree\n")
    (hunk,) = vcs.status(*who)["files"][0]["hunks"]
    vcs.stage_hunks(*who, hunk_ids=[hunk["id"]])
    done = fx.commit(vcs, who, ["a.txt"], "edit a")
    assert done["gate_identity"]["gate_invoked"] is True
    assert fx.git("rev-parse HEAD", lease["path"]) == done["commit"]
    # the committed branch is not in the base yet, so release keeps it and names the anchor
    kept = service.release(*who)
    assert kept["removed"] is False and "feat/e2e" in kept["recovery_anchor"]
    assert Path(lease["path"]).exists()


# -- RM-GOVERNANCE-R041.2: a write needs a live lease ---------------------------------
class _Clock:
    def __init__(self) -> None:
        from datetime import UTC, datetime

        self.now = datetime.now(UTC)

    def __call__(self):
        return self.now


def _writes(vcs, checkout_id: str, fence: str) -> list:
    """Every write action of ``rm_workspace_vcs``, as calls."""
    return [
        lambda: vcs.stage_hunks(checkout_id, fence, paths=["a.txt"]),
        lambda: vcs.unstage_hunks(checkout_id, fence, paths=["a.txt"]),
        lambda: vcs.commit(checkout_id, fence, ["a.txt"], "message"),
        lambda: vcs.branch(checkout_id, fence, "feat/other"),
        lambda: vcs.switch(checkout_id, fence, "main"),
        lambda: vcs.push(checkout_id, fence),
    ]


def test_no_write_is_admitted_in_any_state_but_active(tmp_path: Path) -> None:
    from repository_manager.lane_record import LaneLifecycleState
    from repository_manager.workspace_vcs import WorkspaceVcs

    service = fx.make_service(tmp_path, fx.make_repository(tmp_path))
    vcs = WorkspaceVcs(service, enqueue=lambda *a, **k: {"id": "x"})
    lease = service.allocate(_request())
    checkout, fence = lease["checkout_id"], lease["fence_token"]
    record = service.registry.require(checkout)
    assert record.state is LaneLifecycleState.ACTIVE
    assert service.require_live(checkout, fence, "acme").state is LaneLifecycleState.ACTIVE
    with pytest.raises(WorkspaceRefusal) as wrong:
        service.require_live(checkout, "fence:wrong", "acme")
    assert wrong.value.code == "WORKSPACE_FORBIDDEN"
    service.registry.submit(checkout, owner_id="alice", fence=fence)
    for write in _writes(vcs, checkout, fence):
        assert _code(write) == "WORKSPACE_STATE_ILLEGAL"  # Submitted
    service.registry.finish(checkout, owner_id="alice", fence=fence)
    for write in _writes(vcs, checkout, fence):
        assert _code(write) == "WORKSPACE_STATE_ILLEGAL"  # Landed


def test_a_lapsed_lease_refuses_before_the_sweep_runs(tmp_path: Path) -> None:
    from datetime import timedelta

    from repository_manager.lane_record import LaneLifecycleState
    from repository_manager.workspace_vcs import WorkspaceVcs

    clock = _Clock()
    service = fx.make_service(tmp_path, fx.make_repository(tmp_path), clock=clock)
    vcs = WorkspaceVcs(service, enqueue=lambda *a, **k: {"id": "x"})
    lease = service.allocate(replace(_request(), lease_ttl_s=60))
    checkout, fence = lease["checkout_id"], lease["fence_token"]
    clock.now += timedelta(seconds=61)  # the registry has not run Expire yet
    assert service.registry.require(checkout).state is LaneLifecycleState.ACTIVE
    for write in _writes(vcs, checkout, fence):
        assert _code(write) == "WORKSPACE_STATE_ILLEGAL"
    assert service.registry.require(checkout).state is LaneLifecycleState.EXPIRED
    assert _code(lambda: service.heartbeat(checkout, fence, "acme")) == "WORKSPACE_STATE_ILLEGAL"


def test_an_expired_dirty_checkout_keeps_its_files(tmp_path: Path) -> None:
    from datetime import timedelta

    clock = _Clock()
    service = fx.make_service(tmp_path, fx.make_repository(tmp_path), clock=clock)
    lease = service.allocate(replace(_request(), lease_ttl_s=60))
    (Path(lease["path"]) / "a.txt").write_text("unsaved work\n")
    clock.now += timedelta(seconds=61)
    assert service.expire_due() == (lease["checkout_id"],)
    assert service.expire_due() == ()
    assert (Path(lease["path"]) / "a.txt").read_text() == "unsaved work\n"
    assert _code(lambda: service.release(lease["checkout_id"], lease["fence_token"], "acme")) == (
        "WORKSPACE_STATE_ILLEGAL"
    )
