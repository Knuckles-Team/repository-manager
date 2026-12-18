"""Plan, inspect and advance a release train: the one entry the CLI and the served tool share (RM-RELEASE-R010..R013)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from repository_manager.release_train import candidate as candidate_machine
from repository_manager.release_train import store
from repository_manager.release_train.declared import Package
from repository_manager.release_train.index import published_versions
from repository_manager.release_train.machine import Facts, new_train, transition
from repository_manager.release_train.order import compute_order
from repository_manager.release_train.phases import check_phases
from repository_manager.release_train.refusal import Refusal
from repository_manager.release_train.workspace import (
    git_reader,
    manifest_phases,
    read_workspace,
)

Index = Callable[[Sequence[str]], tuple[Mapping[str, Sequence[str]], dict[str, str]]]

REDUNDANCY = (
    "The computed order contains every ordering the maintenance phases state, and the phases state some it cannot "
    "(a bulk phase releases a package with the packages it requires). Remove maintenance.phases from the manifest; "
    "the delay between layers becomes the train's own policy."
)


def read_fleet(manifest: Path, root: Path) -> list[Package]:
    return read_workspace(manifest, root, git_reader)


def order_report(manifest: Path, root: Path) -> dict[str, Any]:
    """The computed order and how the manifest phases compare with it."""
    packages = read_fleet(manifest, root)
    order = compute_order(packages)
    findings = check_phases(packages, manifest_phases(manifest))
    return {
        "packages": len(packages),
        "layers": [list(layer) for layer in order.layers],
        "phase_findings": [f.text() for f in findings],
        "phases_redundant": True,
        "proposal": REDUNDANCY,
    }


def candidate_path(train_id: str, package_id: str, root: Path | None = None) -> Path:
    return (
        store.path_of(train_id, root).with_suffix("")
        / f"{package_id.replace(':', '_').replace('/', '_')}.candidate.json"
    )


def plan_train(
    train_id: str,
    manifest: Path,
    root: Path,
    *,
    only: Sequence[str] = (),
    index: Index | None = None,
    state_root: Path | None = None,
) -> dict[str, Any]:
    """Compute the order, check the phases against it, and save an ORDERED train of every unpublished package."""
    packages = read_fleet(manifest, root)
    chosen = [
        p
        for p in packages
        if not only or p.name in only or p.repo.rsplit("/", 1)[-1] in only
    ]
    versions, errors = (index or published_versions)([p.id for p in chosen])
    if errors:
        raise Refusal(
            "TRAIN_RECORD_UNREADABLE",
            "index unreachable for " + ", ".join(sorted(errors)),
        )
    record = new_train(train_id, chosen, index=versions)
    findings = [f.text() for f in check_phases(packages, manifest_phases(manifest))]
    record = transition(record, "order", facts=Facts(phase_violations=findings))
    store.save(store.path_of(train_id, state_root), record)
    return record


def _package_facts(
    record: dict[str, Any],
    train_id: str,
    package: str | None,
    event: str,
    index: Index | None,
    state_root: Path | None,
) -> tuple[Path | None, dict[str, str], Mapping[str, Sequence[str]]]:
    """The candidate file of the package, its state, and (for a publication) the index versions it needs."""
    if package is None or package not in record["packages"]:
        return None, {}, {}
    member = record["packages"][package]
    file = candidate_path(train_id, package, state_root)
    seen = candidate_machine.record_state(file)
    deps = [f"{member['ecosystem']}:{n['package']}" for n in member["needs"]]
    versions = (
        (index or published_versions)(deps)[0] if event == "begin_publish" else {}
    )
    return file, ({package: seen} if seen else {}), versions


def advance_train(
    train_id: str,
    event: str,
    package: str | None = None,
    *,
    index: Index | None = None,
    state_root: Path | None = None,
    evidence: Path | None = None,
    files: Sequence[Path] = (),
    signer: str = "",
    reason: str = "",
    drive: Callable[..., str] = candidate_machine.advance,
) -> dict[str, Any]:
    """One event on the saved train; ``begin_publish`` and ``interrupt`` also drive the package's candidate."""
    path = store.path_of(train_id, state_root)
    record = store.load(path)
    file, candidates, versions = _package_facts(
        record, train_id, package, event, index, state_root
    )
    if event == "interrupt" and file is not None and package is not None:
        if record["packages"][package]["state"] == "PUBLISHING":
            drive(file, "interrupt", reason=reason)
            candidates[package] = candidate_machine.record_state(file) or ""
    after = transition(
        record, event, package, Facts(candidates=candidates, index=versions)
    )
    if event == "begin_publish" and file is not None:
        drive(file, "begin_publish", evidence=evidence, files=files)
    store.save(path, after)
    return after
