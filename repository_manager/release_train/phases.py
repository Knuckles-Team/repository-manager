"""The manifest phases checked against the computed order (RM-RELEASE-R010.2).

A phase is allowed to say nothing the declared dependencies do not say. A package in an earlier phase than one it
requires is refused, and so is a bulk phase (everything released together) that holds a package and one it requires.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from repository_manager.release_train.declared import Package
from repository_manager.release_train.order import fleet_edges


@dataclass(frozen=True)
class PhaseFinding:
    dependent: str
    dependency: str
    requirement: str
    dependent_phase: int
    dependency_phase: int
    kind: str  # "later-phase" | "bulk-phase"

    def text(self) -> str:
        where = (
            f"phase {self.dependent_phase} runs before phase {self.dependency_phase}"
            if self.kind == "later-phase"
            else f"both sit in bulk phase {self.dependent_phase}, released together"
        )
        return (
            f"{self.dependent} requires {self.requirement} ({self.dependency}): {where}"
        )


def phase_of(
    packages: Iterable[Package], phases: Sequence[Mapping[str, Any]]
) -> dict[str, int]:
    """Package id -> phase number: the listed projects, and every unlisted package in the bulk phase."""
    listed: dict[str, int] = {}
    bulk_number: int | None = None
    for phase in phases:
        number = int(phase.get("phase", 0))
        if phase.get("bulk_bump") and not phase.get("projects"):
            bulk_number = number
        for project in phase.get("projects") or []:
            listed[str(project).rsplit("/", 1)[-1]] = number
    out: dict[str, int] = {}
    for package in packages:
        found = listed.get(package.repo.rsplit("/", 1)[-1], bulk_number)
        if found is not None:
            out[package.id] = found
    return out


def check_phases(
    packages: Sequence[Package], phases: Sequence[Mapping[str, Any]]
) -> list[PhaseFinding]:
    """Every declared dependency the phases would release in the wrong order (or at the same instant)."""
    numbers = phase_of(packages, phases)
    bulk = {int(p["phase"]) for p in phases if p.get("bulk_bump")}
    findings: list[PhaseFinding] = []
    for dependent, found in fleet_edges(packages).items():
        for dependency, need in found:
            a, b = numbers.get(dependent), numbers.get(dependency)
            if a is None or b is None:
                continue
            if a < b:
                findings.append(
                    PhaseFinding(
                        dependent, dependency, need.text(), a, b, "later-phase"
                    )
                )
            elif a == b and a in bulk:
                findings.append(
                    PhaseFinding(dependent, dependency, need.text(), a, b, "bulk-phase")
                )
    return sorted(
        set(findings), key=lambda f: (f.dependent, f.dependency, f.requirement)
    )
