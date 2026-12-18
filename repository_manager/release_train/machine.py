"""The release train: one closed state machine over every package of a release (RM-RELEASE-R010..R013).

Train states:   PLANNED -> ORDERED -> RUNNING -> COMPLETE, and ABORTED from any state before COMPLETE.
Package states: WAITING -> CANDIDATE -> SIGNED_OFF -> PUBLISHING -> PUBLISHED, with INTERRUPTED (a publication that
                stopped; ``begin_publish`` runs it again) and FAILED (the candidate ended as failed, withdrawn or
                superseded; ``reseal`` returns to WAITING for a new candidate).

Per-package publication is the pipelines release candidate machine (PIPE-RELEASE-R035.1); the train never repeats it.
Its guards read the candidate record's state as a fact and the train adds the one guard that machine cannot have:
a package starts PUBLISHING only after every package it requires, at the version it requires, is published or is
already on the index (``RELEASE_DEPENDENCY_UNMET``).

The state is data: a JSON record. ``transition`` is the only function that assigns a ``state``; it returns a new
record or raises a typed ``Refusal`` and leaves the record as it was. ``TRAIN_TABLE`` and ``PACKAGE_TABLE`` are the
edge tables; ``ontology/release_train.ttl`` declares the same machine and a test keeps the two equal.

Formal: PIPE-RELEASE-FORMAL-no-publish-before-dependencies (Lean theorem ``Train.noPublishBeforeDependencies``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from repository_manager.release_train.declared import Need
from repository_manager.release_train.order import Order, compute_order
from repository_manager.release_train.refusal import Refusal
from repository_manager.rollout_refs import admits

SCHEMA = 1
TRAIN_STATES = ("PLANNED", "ORDERED", "RUNNING", "COMPLETE", "ABORTED")
PACKAGE_STATES = (
    "WAITING",
    "CANDIDATE",
    "SIGNED_OFF",
    "PUBLISHING",
    "PUBLISHED",
    "INTERRUPTED",
    "FAILED",
)
TRAIN_EVENTS = ("order", "start", "finish", "abort")
PACKAGE_EVENTS = (
    "seal_candidate",
    "sign_off",
    "begin_publish",
    "confirm_published",
    "interrupt",
    "fail",
    "reseal",
)

TRAIN_TABLE: dict[tuple[str, str], str] = {
    ("PLANNED", "order"): "ORDERED",
    ("ORDERED", "start"): "RUNNING",
    ("RUNNING", "finish"): "COMPLETE",
    **{(s, "abort"): "ABORTED" for s in ("PLANNED", "ORDERED", "RUNNING")},
}

PACKAGE_TABLE: dict[tuple[str, str], str] = {
    ("WAITING", "seal_candidate"): "CANDIDATE",
    ("CANDIDATE", "sign_off"): "SIGNED_OFF",
    ("SIGNED_OFF", "begin_publish"): "PUBLISHING",
    ("INTERRUPTED", "begin_publish"): "PUBLISHING",
    ("PUBLISHING", "confirm_published"): "PUBLISHED",
    ("PUBLISHING", "interrupt"): "INTERRUPTED",
    ("CANDIDATE", "fail"): "FAILED",
    ("SIGNED_OFF", "fail"): "FAILED",
    ("FAILED", "reseal"): "WAITING",
}

#: The candidate record state each package event requires (the candidate machine's own state names).
CANDIDATE_REQUIRES: dict[str, tuple[str, ...]] = {
    "seal_candidate": ("BUILT", "SMOKING", "EVIDENCED"),
    "sign_off": ("SIGNED_OFF",),
    "begin_publish": ("SIGNED_OFF",),
    "confirm_published": ("PUBLISHED",),
    "interrupt": ("SIGNED_OFF",),
    "fail": ("FAILED", "WITHDRAWN", "SUPERSEDED"),
}


@dataclass(frozen=True)
class Facts:
    """What the guards read and the machine does not own, gathered by the caller before each event."""

    candidates: Mapping[str, str] = field(
        default_factory=dict
    )  #: package id -> candidate record state
    index: Mapping[str, Sequence[str]] = field(
        default_factory=dict
    )  #: package id -> versions on the index
    phase_violations: Sequence[
        str
    ] = ()  #: manifest phases that contradict the computed order
    now: datetime | None = None


def new_train(
    train_id: str,
    packages: Sequence[Any],
    *,
    kind: str = "release",
    index: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """A PLANNED train for ``packages`` (release_train.declared.Package); only unpublished versions are members."""
    index = index or {}
    members = {
        p.id: p for p in packages if p.version and p.version not in index.get(p.id, ())
    }
    record: dict[str, Any] = {
        "schema": SCHEMA,
        "train_id": train_id,
        "kind": kind,
        "state": "PLANNED",
        "order": [],
        "packages": {
            pid: {
                "state": "WAITING",
                "version": p.version,
                "repo": p.repo,
                "needs": [
                    {"package": n.package, "spec": n.spec, "kind": n.kind}
                    for n in p.needs
                    if n.gating and f"{p.ecosystem}:{n.package}" != pid
                ],
                "ecosystem": p.ecosystem,
            }
            for pid, p in sorted(members.items())
        },
        "history": [],
    }
    return record


def _readable(record: object) -> dict[str, Any]:
    if (
        not isinstance(record, dict)
        or record.get("schema") != SCHEMA
        or record.get("state") not in TRAIN_STATES
        or not isinstance(record.get("packages"), dict)
        or not isinstance(record.get("history"), list)
        or any(
            p.get("state") not in PACKAGE_STATES for p in record["packages"].values()
        )
    ):
        raise Refusal("TRAIN_RECORD_UNREADABLE", "not a schema 1 release train record")
    return record


def _needs_of(record: Mapping[str, Any], pid: str) -> list[tuple[str, Need]]:
    pkg = record["packages"][pid]
    return [
        (f"{pkg['ecosystem']}:{n['package']}", Need(n["package"], n["spec"], n["kind"]))
        for n in pkg["needs"]
    ]


def unmet_requirements(record: Mapping[str, Any], pid: str, facts: Facts) -> list[str]:
    """The requirements of ``pid`` that are neither published by this train nor already on the index."""
    pkg = record["packages"][pid]
    unmet = []
    for dep, need in _needs_of(record, pid):
        member = record["packages"].get(dep)
        ecosystem = pkg["ecosystem"]
        if (
            member is not None
            and member["state"] == "PUBLISHED"
            and admits(need.spec, member["version"], ecosystem)
        ):
            continue
        if any(admits(need.spec, v, ecosystem) for v in facts.index.get(dep, ())):
            continue
        unmet.append(need.text())
    return unmet


def _order_of(record: Mapping[str, Any]) -> Order:
    """The order of the members, from the declared requirements stored in the record."""
    from repository_manager.release_train.declared import Package

    packages = [
        Package(
            p["ecosystem"],
            pid.split(":", 1)[1],
            p["version"],
            p["repo"],
            tuple(Need(n["package"], n["spec"], n["kind"]) for n in p["needs"]),
        )
        for pid, p in record["packages"].items()
    ]
    return compute_order(packages)


def _guard_package(record: dict[str, Any], event: str, pid: str, facts: Facts) -> None:
    wanted = CANDIDATE_REQUIRES.get(event)
    if wanted is not None:
        seen = facts.candidates.get(pid)
        if seen not in wanted:
            raise Refusal(
                "CANDIDATE_STATE_MISMATCH",
                f"{pid} needs a candidate in {'/'.join(wanted)} for {event}, found {seen}",
            )
    if event == "begin_publish":
        unmet = unmet_requirements(record, pid, facts)
        if unmet:
            raise Refusal(
                "RELEASE_DEPENDENCY_UNMET", f"{pid} requires {', '.join(unmet)}"
            )


def _guard_train(record: dict[str, Any], event: str, facts: Facts) -> None:
    if event == "order":
        if facts.phase_violations:
            raise Refusal("PHASE_ORDER_VIOLATION", "; ".join(facts.phase_violations))
        _order_of(record)
    elif event == "finish":
        open_ = sorted(
            pid for pid, p in record["packages"].items() if p["state"] != "PUBLISHED"
        )
        if open_:
            raise Refusal("TRAIN_INCOMPLETE", f"not published: {', '.join(open_)}")


def _train_target(record: dict[str, Any], event: str, facts: Facts) -> str:
    target = TRAIN_TABLE.get((record["state"], event))
    if target is None:
        raise Refusal(
            "ILLEGAL_TRANSITION", f"no edge from train {record['state']} on {event}"
        )
    _guard_train(record, event, facts)
    return target


def _package_target(
    record: dict[str, Any], event: str, package: str | None, facts: Facts
) -> str:
    if package is None or package not in record["packages"]:
        raise Refusal(
            "UNKNOWN_PACKAGE",
            f"{package} is not a member of train {record['train_id']}",
        )
    if record["state"] != "RUNNING":
        raise Refusal("TRAIN_NOT_RUNNING", f"train is {record['state']}")
    current = record["packages"][package]["state"]
    target = PACKAGE_TABLE.get((current, event))
    if target is None:
        raise Refusal(
            "ILLEGAL_TRANSITION", f"no edge from {package} {current} on {event}"
        )
    _guard_package(record, event, package, facts)
    return target


def transition(
    record: dict[str, Any],
    event: str,
    package: str | None = None,
    facts: Facts | None = None,
) -> dict[str, Any]:
    """The record after one event: a new dict or a Refusal. The only function that assigns ``state``."""
    facts = facts or Facts()
    record = _readable(record)
    entry: dict[str, Any] = {
        "event": event,
        "at": (facts.now or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if event in TRAIN_EVENTS:
        target = _train_target(record, event, facts)
        after = {**record, "state": target}
        if event == "order":
            after["order"] = [list(layer) for layer in _order_of(record).layers]
        entry |= {"from": record["state"], "to": target}
    elif event in PACKAGE_EVENTS:
        target = _package_target(record, event, package, facts)
        current = record["packages"][package]
        after = {
            **record,
            "packages": {**record["packages"], package: {**current, "state": target}},
        }
        entry |= {"package": package, "from": current["state"], "to": target}
    else:
        raise Refusal("ILLEGAL_TRANSITION", f"unknown event {event}")
    return {**after, "history": [*record["history"], entry]}
