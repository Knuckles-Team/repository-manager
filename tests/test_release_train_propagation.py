"""RM-RELEASE-R030: a propagation waits on the train's order, the only ordering of the fleet."""

from __future__ import annotations

import pytest

from repository_manager import rollout_graph
from repository_manager.release_train.order import fleet_edges
from tests.release_train_support import pkg

pytestmark = pytest.mark.spec("RM-RELEASE-R030")


def test_the_propagation_has_no_ordering_of_its_own() -> None:
    import inspect

    source = inspect.getsource(rollout_graph._wait_for_released_dependencies)
    assert "repository_dependencies" in source and "project_edges" not in source


def test_the_edges_the_propagation_waits_on_are_the_trains() -> None:
    fleet = [pkg("cm", "2", "tun>=3"), pkg("tun", "3"), pkg("other", "1")]
    edges = fleet_edges(fleet)
    assert [d for d, _ in edges["python:cm"]] == ["python:tun"] and edges[
        "python:other"
    ] == ()
