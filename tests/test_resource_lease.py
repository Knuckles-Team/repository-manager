"""RM-GOVERNANCE-R023: heavy gates run on a leased slot of an inventory host."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, cast
from unittest import mock

import pytest

from repository_manager import gates
from repository_manager.governance import lanes

INVENTORY = """\
all:
  children:
    builders:
      hosts:
        alpha:
          capacity: {heavy-gate: 2}
        beta:
          capacity: {heavy-gate: 1}
"""


@pytest.fixture
def inventory(tmp_path: Path) -> Path:
    path = tmp_path / "inventory.yml"
    path.write_text(INVENTORY, encoding="utf-8")
    return path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "host-leases"


@pytest.mark.spec("RM-GOVERNANCE-R023.1")
def test_host_lease_fields(inventory: Path, root: Path) -> None:
    with lanes.hold_host_lease(
        "heavy-gate", inventory_file=inventory, lane="a", lease_root=root
    ) as lease:
        assert isinstance(lease, lanes.HostLease)
        assert (lease.host_id, lease.resource, lease.slot, lease.capacity) == (
            "alpha",
            "heavy-gate",
            0,
            2,
        )
        assert len(lease.fence_token) == 32
        with pytest.raises(AttributeError):
            cast("Any", lease).slot = 3


@pytest.mark.spec("RM-GOVERNANCE-R023.2")
def test_capacity_read_from_inventory(inventory: Path, tmp_path: Path) -> None:
    assert lanes.load_host_capacity("heavy-gate", inventory) == {"alpha": 2, "beta": 1}
    with pytest.raises(lanes.LaneArbitrationError, match="no capacity"):
        lanes.load_host_capacity("gpu", inventory)


@pytest.mark.spec("RM-GOVERNANCE-R023.3")
def test_slot_counted_per_host(inventory: Path, root: Path) -> None:
    with lanes.hold_host_lease(
        "heavy-gate", inventory_file=inventory, lane="a", lease_root=root
    ) as first:
        with lanes.hold_host_lease(
            "heavy-gate", inventory_file=inventory, lane="b", lease_root=root
        ) as second:
            with lanes.hold_host_lease(
                "heavy-gate", inventory_file=inventory, lane="c", lease_root=root
            ) as third:
                assert (first.host_id, first.slot) == ("alpha", 0)
                assert (second.host_id, second.slot) == ("alpha", 1)
                assert (third.host_id, third.slot) == ("beta", 0)
        with pytest.raises(lanes.LaneArbitrationError, match="at most one slot"):
            with lanes.hold_host_lease(
                "heavy-gate", inventory_file=inventory, lane="a", lease_root=root
            ):
                pass


@pytest.mark.spec("RM-GOVERNANCE-R023.4")
def test_all_hosts_full_refuses(inventory: Path, root: Path) -> None:
    caps = {"alpha": 1, "beta": 1}
    with lanes.hold_host_lease(
        "heavy-gate", capacities=caps, lane="a", lease_root=root
    ):
        with lanes.hold_host_lease(
            "heavy-gate", capacities=caps, lane="b", lease_root=root
        ):
            with pytest.raises(lanes.LeaseUnavailable) as err:
                with lanes.hold_host_lease(
                    "heavy-gate", capacities=caps, lane="c", lease_root=root
                ):
                    pytest.fail("ran on an unleased host")
    assert set(err.value.holder["holders_by_host"]) == {"alpha", "beta"}


@pytest.mark.spec("RM-GOVERNANCE-R023.5")
def test_expired_fence_releases_slot(root: Path) -> None:
    caps = {"alpha": 1}
    slot = lanes._host_slot_file(root, "heavy-gate", "alpha", 0)
    slot.write_text(
        json.dumps(
            {
                "lane": "crashed",
                "host": "elsewhere",
                "pid": 1,
                "expires_at": "2000-01-01T00:00:00+00:00",
                "fence": "old",
            }
        ),
        encoding="utf-8",
    )
    with lanes.hold_host_lease(
        "heavy-gate", capacities=caps, lane="new", lease_root=root
    ) as lease:
        assert lease.fence_token != "old"


@pytest.mark.spec("RM-GOVERNANCE-R023.6")
def test_gate_runner_acquires_and_releases(
    inventory: Path, root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(lanes.HOST_INVENTORY_FILE_ENV, str(inventory))
    monkeypatch.setattr(lanes, "_host_lease_root", lambda _r: root)
    (tmp_path / ".pre-commit-config.yaml").write_text("repos: []\n")
    seen: list[list[str]] = []

    def fake_pre_commit(*_a, **_k):
        seen.append(sorted(p.name for p in root.rglob("*.lease")))
        return subprocess.CompletedProcess([], 0, stdout="", stderr="")

    with mock.patch.object(gates, "_run_pre_commit", side_effect=fake_pre_commit):
        done = gates.run_gate_stage(str(tmp_path), "heavy", record=False)
    assert done.success and seen == [["0.lease"]]
    assert list(root.rglob("*.lease")) == []

    with mock.patch.object(gates, "_run_pre_commit", side_effect=RuntimeError("boom")):
        failed = gates.run_gate_stage(str(tmp_path), "heavy", record=False)
    assert not failed.success
    assert list(root.rglob("*.lease")) == []
