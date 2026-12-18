"""The release order: layers computed from declared dependencies alone (RM-RELEASE-R010)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from repository_manager.release_train.declared import GATING, Need, Package
from repository_manager.release_train.refusal import Refusal


@dataclass(frozen=True)
class Order:
    """Layers of package ids; every package sits one layer after its last in-fleet dependency."""

    layers: tuple[tuple[str, ...], ...]
    depends_on: Mapping[str, tuple[tuple[str, Need], ...]]

    def layer_of(self, package_id: str) -> int:
        for index, layer in enumerate(self.layers):
            if package_id in layer:
                return index
        raise KeyError(package_id)

    def flat(self) -> list[str]:
        return [p for layer in self.layers for p in layer]


def fleet_edges(packages: Iterable[Package]) -> dict[str, tuple[tuple[str, Need], ...]]:
    """For each package, the (dependency id, need) pairs whose dependency is another fleet package."""
    by_id = {p.id: p for p in packages}
    edges: dict[str, tuple[tuple[str, Need], ...]] = {}
    for package in by_id.values():
        found = []
        for need in package.needs:
            dep = f"{package.ecosystem}:{need.package}"
            if need.gating and dep in by_id and dep != package.id:
                found.append((dep, need))
        edges[package.id] = tuple(found)
    return edges


def _cycle(remaining: dict[str, set[str]]) -> list[str]:
    """One concrete dependency cycle inside the packages Kahn's pass could not place."""
    node = min(remaining)
    seen: list[str] = []
    while node not in seen:
        seen.append(node)
        node = min(d for d in remaining[node] if d in remaining)
    return [*seen[seen.index(node) :], node]


def _layers(
    edges: dict[str, tuple[tuple[str, Need], ...]],
) -> tuple[tuple[str, ...], ...]:
    """Kahn's layering; a cycle is ``RELEASE_ORDER_CYCLE`` naming one concrete cycle."""
    remaining = {pid: {dep for dep, _ in found} for pid, found in edges.items()}
    layers: list[tuple[str, ...]] = []
    while remaining:
        ready = tuple(sorted(pid for pid, deps in remaining.items() if not deps))
        if not ready:
            raise Refusal("RELEASE_ORDER_CYCLE", " -> ".join(_cycle(remaining)))
        layers.append(ready)
        remaining = _without(remaining, ready)
    return tuple(layers)


def _without(
    remaining: dict[str, set[str]], placed: tuple[str, ...]
) -> dict[str, set[str]]:
    return {
        pid: deps - set(placed) for pid, deps in remaining.items() if pid not in placed
    }


def compute_order(packages: Iterable[Package]) -> Order:
    """Layer the fleet by declared dependencies; a cycle is ``RELEASE_ORDER_CYCLE`` naming one cycle."""
    packages = list(packages)
    ids = [p.id for p in packages]
    duplicated = sorted({i for i in ids if ids.count(i) > 1})
    if duplicated:
        raise Refusal(
            "RELEASE_PACKAGE_AMBIGUOUS",
            f"owned by more than one repository: {', '.join(duplicated)}",
        )
    edges = fleet_edges(packages)
    return Order(_layers(edges), edges)


def repository_dependencies(packages: Iterable[Package]) -> dict[str, set[str]]:
    """Repository -> the repositories it requires, from the same edges the order uses."""
    packages = list(packages)
    repo_of = {p.id: p.repo for p in packages}
    return {
        repo_of[pid]: {repo_of[dep] for dep, _ in found}
        for pid, found in fleet_edges(packages).items()
    }


__all__ = ["GATING", "Order", "compute_order", "fleet_edges", "repository_dependencies"]
