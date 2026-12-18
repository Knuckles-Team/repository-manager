"""RM-RELEASE-R026, R027: the release order is computed from declared dependencies and the phases must agree."""

from __future__ import annotations

from typing import Any

import pytest

from repository_manager.release_train.declared import read_repository
from repository_manager.release_train.order import compute_order
from repository_manager.release_train.phases import check_phases
from repository_manager.release_train.refusal import Refusal
from tests.release_train_support import pkg

PYPROJECT = """
[build-system]
requires = ["setuptools>=61", "scion-sdk>=1"]
[project]
name = "Container_Manager.MCP"
version = "2.0.0"
dependencies = ["tunnel-manager>=3.6.0", "requests; python_version>'3'"]
[project.optional-dependencies]
mcp = ["scion-sdk[mcp]>=0.14"]
[dependency-groups]
dev = ["pytest>=9"]
"""


def test_declared_reads_runtime_extras_build_and_dev_edges() -> None:
    (package,) = read_repository("connectors/cm", {"pyproject.toml": PYPROJECT}.get)
    assert package.id == "python:container-manager-mcp" and package.version == "2.0.0"
    kinds = {(n.package, n.kind) for n in package.needs}
    assert ("tunnel-manager", "runtime") in kinds
    assert ("scion-sdk", "optional") in kinds
    assert ("scion-sdk", "build") in kinds
    assert ("pytest", "dev") in kinds


def test_declared_reads_package_json_and_a_dynamic_version() -> None:
    text = '{"name": "@acme/City", "version": "1.2.3", "dependencies": {"a": "^1"}, "devDependencies": {"b": "^2"}}'
    (node,) = read_repository("city", {"package.json": text}.get)
    assert node.id == "node:@acme/city" and {
        (n.package, n.kind) for n in node.needs
    } == {("a", "runtime"), ("b", "dev")}
    files = {
        "pyproject.toml": '[project]\nname="x"\ndynamic=["version"]\n[tool.setuptools.dynamic]\nversion={attr="x.version.__version__"}\n',
        "x/version.py": '__version__ = "4.5.6"\n',
    }
    (dyn,) = read_repository("x", files.get)
    assert dyn.version == "4.5.6"
    cargo = {
        "pyproject.toml": '[project]\nname="m"\ndynamic=["version"]\n',
        "Cargo.toml": '[package]\nversion="7.8.9"\n',
    }
    assert read_repository("m", cargo.get)[0].version == "7.8.9"


def test_the_order_puts_a_dependency_before_its_dependent() -> None:
    fleet = [
        pkg("container-manager-mcp", "2.0.0", "tunnel-manager>=3.6.0"),
        pkg("tunnel-manager", "3.6.0", "scion-sdk>=0.14"),
        pkg("scion-sdk", "0.14.1"),
        pkg("solo", "1.0.0"),
    ]
    order = compute_order(fleet)
    assert order.layers == (
        ("python:scion-sdk", "python:solo"),
        ("python:tunnel-manager",),
        ("python:container-manager-mcp",),
    )
    assert order.flat().index("python:tunnel-manager") < order.flat().index(
        "python:container-manager-mcp"
    )


def test_an_optional_extra_orders_but_a_dev_group_does_not() -> None:
    fleet = [pkg("a", "1", "extra:b>=1"), pkg("b", "1"), pkg("c", "1", "dev:a>=1")]
    order = compute_order(fleet)
    assert order.layer_of("python:a") == 1 and order.layer_of("python:c") == 0


def test_a_cycle_is_refused_and_names_the_cycle() -> None:
    with pytest.raises(Refusal) as refused:
        compute_order([pkg("a", "1", "b"), pkg("b", "1", "a")])
    assert (
        refused.value.code == "RELEASE_ORDER_CYCLE"
        and "python:a" in refused.value.detail
    )


def test_a_package_owned_twice_is_refused() -> None:
    with pytest.raises(Refusal) as refused:
        compute_order([pkg("a", "1", repo="x/a"), pkg("a", "1", repo="y/a")])
    assert refused.value.code == "RELEASE_PACKAGE_AMBIGUOUS"


PHASES: list[dict[str, Any]] = [
    {"phase": 1, "projects": ["tunnel-manager"]},
    {"phase": 2, "projects": ["early"]},
    {"phase": 3, "bulk_bump": True},
]


@pytest.mark.spec("RM-RELEASE-R027")
def test_phases_refuse_a_package_before_one_it_requires() -> None:
    fleet = [
        pkg("first", "1", "early>=1", repo="connectors/tunnel-manager"),
        pkg("early", "1"),
    ]
    (finding,) = check_phases(fleet, PHASES)
    assert (
        finding.kind == "later-phase"
        and "first" in finding.text()
        and "early>=1" in finding.text()
    )


@pytest.mark.spec("RM-RELEASE-R027")
def test_a_bulk_phase_that_holds_a_package_and_its_requirement_is_refused() -> None:
    fleet = [
        pkg("container-manager-mcp", "2", "tunnel-manager>=3.6.0"),
        pkg("tunnel-manager", "3.6.0"),
    ]
    (finding,) = check_phases(fleet, [{"phase": 9, "bulk_bump": True}])
    assert (
        finding.kind == "bulk-phase" and finding.requirement == "tunnel-manager>=3.6.0"
    )


@pytest.mark.spec("RM-RELEASE-R027")
def test_phases_that_agree_with_the_order_have_no_finding() -> None:
    fleet = [pkg("late", "1", "tunnel-manager>=1"), pkg("tunnel-manager", "1")]
    assert (
        check_phases(
            fleet,
            [
                {"phase": 1, "projects": ["tunnel-manager"]},
                {"phase": 2, "projects": ["late"]},
            ],
        )
        == []
    )


pytestmark = pytest.mark.spec("RM-RELEASE-R026")
