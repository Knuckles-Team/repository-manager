"""RM-RELEASE-R028, R029: the train is a closed state machine with typed refusals and one dependency guard."""

from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

import pytest

from repository_manager.release_train import machine, store
from repository_manager.release_train.machine import Facts, new_train, transition
from repository_manager.release_train.refusal import CODES, Refusal
from tests.release_train_support import pkg

pytestmark = pytest.mark.spec("RM-RELEASE-R028")

FLEET = [
    pkg("container-manager-mcp", "2.0.0", "tunnel-manager>=3.6.0"),
    pkg("tunnel-manager", "3.6.0"),
]
CM, TM = "python:container-manager-mcp", "python:tunnel-manager"


def running(states: dict[str, str] | None = None) -> dict:
    record = transition(new_train("t1", FLEET), "order")
    record = transition(record, "start")
    for pid, state in (states or {}).items():
        record["packages"][pid]["state"] = state
    return record


def test_planned_train_has_every_unpublished_package_waiting() -> None:
    record = new_train(
        "t1", [*FLEET, pkg("old", "1.0.0")], index={"python:old": ["1.0.0"]}
    )
    assert record["state"] == "PLANNED" and sorted(record["packages"]) == [CM, TM]
    assert all(p["state"] == "WAITING" for p in record["packages"].values())


def test_order_stores_the_computed_layers() -> None:
    record = transition(new_train("t1", FLEET), "order")
    assert record["state"] == "ORDERED" and record["order"] == [[TM], [CM]]


def test_order_is_refused_for_a_phase_that_contradicts_it() -> None:
    with pytest.raises(Refusal) as refused:
        transition(
            new_train("t1", FLEET),
            "order",
            facts=Facts(phase_violations=["a before b"]),
        )
    assert refused.value.code == "PHASE_ORDER_VIOLATION"


def test_order_is_refused_for_a_cycle() -> None:
    with pytest.raises(Refusal) as refused:
        transition(new_train("t1", [pkg("a", "1", "b"), pkg("b", "1", "a")]), "order")
    assert refused.value.code == "RELEASE_ORDER_CYCLE"


def test_start_and_abort() -> None:
    ordered = transition(new_train("t1", FLEET), "order")
    assert transition(ordered, "start")["state"] == "RUNNING"
    for record in (new_train("t1", FLEET), ordered, running()):
        assert transition(record, "abort")["state"] == "ABORTED"


def test_finish_needs_every_package_published() -> None:
    with pytest.raises(Refusal) as refused:
        transition(running({TM: "PUBLISHED"}), "finish")
    assert refused.value.code == "TRAIN_INCOMPLETE" and CM in refused.value.detail
    assert (
        transition(running({TM: "PUBLISHED", CM: "PUBLISHED"}), "finish")["state"]
        == "COMPLETE"
    )


def test_seal_candidate() -> None:
    after = transition(
        running(), "seal_candidate", TM, Facts(candidates={TM: "EVIDENCED"})
    )
    assert after["packages"][TM]["state"] == "CANDIDATE"


def test_sign_off_follows_the_candidate_record() -> None:
    record = running({TM: "CANDIDATE"})
    after = transition(record, "sign_off", TM, Facts(candidates={TM: "SIGNED_OFF"}))
    assert after["packages"][TM]["state"] == "SIGNED_OFF"
    with pytest.raises(Refusal) as refused:
        transition(record, "sign_off", TM, Facts(candidates={TM: "EVIDENCED"}))
    assert refused.value.code == "CANDIDATE_STATE_MISMATCH"


def test_begin_publish_from_signed_off_and_from_interrupted() -> None:
    for start in ("SIGNED_OFF", "INTERRUPTED"):
        after = transition(
            running({TM: start}),
            "begin_publish",
            TM,
            Facts(candidates={TM: "SIGNED_OFF"}),
        )
        assert after["packages"][TM]["state"] == "PUBLISHING"


def test_confirm_published_and_interrupt() -> None:
    record = running({TM: "PUBLISHING"})
    assert (
        transition(
            record, "confirm_published", TM, Facts(candidates={TM: "PUBLISHED"})
        )["packages"][TM]["state"]
        == "PUBLISHED"
    )
    assert (
        transition(record, "interrupt", TM, Facts(candidates={TM: "SIGNED_OFF"}))[
            "packages"
        ][TM]["state"]
        == "INTERRUPTED"
    )
    with pytest.raises(Refusal) as refused:
        transition(
            record, "confirm_published", TM, Facts(candidates={TM: "SIGNED_OFF"})
        )
    assert refused.value.code == "CANDIDATE_STATE_MISMATCH"


def test_fail_and_reseal() -> None:
    for start in ("CANDIDATE", "SIGNED_OFF"):
        for end in ("FAILED", "WITHDRAWN", "SUPERSEDED"):
            after = transition(
                running({TM: start}), "fail", TM, Facts(candidates={TM: end})
            )
            assert after["packages"][TM]["state"] == "FAILED"
    assert (
        transition(running({TM: "FAILED"}), "reseal", TM)["packages"][TM]["state"]
        == "WAITING"
    )


def test_every_pair_outside_the_tables_is_an_illegal_transition() -> None:
    checked = 0
    for state, event in itertools.product(machine.TRAIN_STATES, machine.TRAIN_EVENTS):
        if (state, event) in machine.TRAIN_TABLE:
            continue
        record = {**running(), "state": state}
        with pytest.raises(Refusal) as refused:
            transition(record, event)
        assert refused.value.code == "ILLEGAL_TRANSITION", (state, event)
        checked += 1
    for state, event in itertools.product(
        machine.PACKAGE_STATES, machine.PACKAGE_EVENTS
    ):
        if (state, event) in machine.PACKAGE_TABLE:
            continue
        with pytest.raises(Refusal) as refused:
            transition(
                running({TM: state}), event, TM, Facts(candidates={TM: "SIGNED_OFF"})
            )
        assert refused.value.code == "ILLEGAL_TRANSITION", (state, event)
        checked += 1
    assert checked == len(machine.TRAIN_STATES) * len(machine.TRAIN_EVENTS) - len(
        machine.TRAIN_TABLE
    ) + len(machine.PACKAGE_STATES) * len(machine.PACKAGE_EVENTS) - len(
        machine.PACKAGE_TABLE
    )


def test_a_package_event_needs_a_running_train_and_a_member() -> None:
    ordered = transition(new_train("t1", FLEET), "order")
    with pytest.raises(Refusal) as refused:
        transition(ordered, "seal_candidate", TM, Facts(candidates={TM: "BUILT"}))
    assert refused.value.code == "TRAIN_NOT_RUNNING"
    with pytest.raises(Refusal) as refused:
        transition(running(), "seal_candidate", "python:nobody")
    assert refused.value.code == "UNKNOWN_PACKAGE"
    with pytest.raises(Refusal) as refused:
        transition(running(), "explode")
    assert refused.value.code == "ILLEGAL_TRANSITION"


def test_a_refusal_leaves_the_record_as_it_was() -> None:
    record = running({CM: "SIGNED_OFF"})
    before = json.dumps(record, sort_keys=True)
    with pytest.raises(Refusal):
        transition(record, "begin_publish", CM, Facts(candidates={CM: "SIGNED_OFF"}))
    assert json.dumps(record, sort_keys=True) == before


def test_history_records_each_event() -> None:
    record = transition(
        running({TM: "CANDIDATE"}), "sign_off", TM, Facts(candidates={TM: "SIGNED_OFF"})
    )
    assert (
        record["history"][-1]["event"] == "sign_off"
        and record["history"][-1]["to"] == "SIGNED_OFF"
    )


def test_the_record_round_trips_through_the_store(tmp_path: Path) -> None:
    path = store.path_of("t1", tmp_path)
    record = running()
    store.save(path, record)
    assert store.load(path) == record
    path.write_text("{}")
    with pytest.raises(Refusal) as refused:
        store.load(path)
    assert refused.value.code == "TRAIN_RECORD_UNREADABLE"
    with pytest.raises(Refusal):
        store.path_of("../escape", tmp_path)


@pytest.mark.spec("RM-RELEASE-R029")
def test_container_manager_cannot_publish_before_tunnel_manager() -> None:
    record = running({CM: "SIGNED_OFF", TM: "WAITING"})
    with pytest.raises(Refusal) as refused:
        transition(record, "begin_publish", CM, Facts(candidates={CM: "SIGNED_OFF"}))
    assert refused.value.code == "RELEASE_DEPENDENCY_UNMET"
    assert "tunnel-manager>=3.6.0" in refused.value.detail


@pytest.mark.spec("RM-RELEASE-R029")
def test_a_published_dependency_at_the_needed_version_admits_the_dependent() -> None:
    record = running({CM: "SIGNED_OFF", TM: "PUBLISHED"})
    after = transition(
        record, "begin_publish", CM, Facts(candidates={CM: "SIGNED_OFF"})
    )
    assert after["packages"][CM]["state"] == "PUBLISHING"


@pytest.mark.spec("RM-RELEASE-R029")
def test_a_dependency_already_on_the_index_at_a_satisfying_version_admits_the_dependent() -> (
    None
):
    record = running({CM: "SIGNED_OFF"})
    ok = Facts(candidates={CM: "SIGNED_OFF"}, index={TM: ["3.5.3", "3.6.0"]})
    assert (
        transition(record, "begin_publish", CM, ok)["packages"][CM]["state"]
        == "PUBLISHING"
    )
    behind = Facts(candidates={CM: "SIGNED_OFF"}, index={TM: ["3.5.3"]})
    with pytest.raises(Refusal) as refused:
        transition(record, "begin_publish", CM, behind)
    assert refused.value.code == "RELEASE_DEPENDENCY_UNMET"


@pytest.mark.spec("RM-RELEASE-R029")
def test_a_published_dependency_below_the_needed_version_does_not_admit() -> None:
    record = running({CM: "SIGNED_OFF", TM: "PUBLISHED"})
    record["packages"][TM]["version"] = "3.5.9"
    with pytest.raises(Refusal) as refused:
        transition(record, "begin_publish", CM, Facts(candidates={CM: "SIGNED_OFF"}))
    assert refused.value.code == "RELEASE_DEPENDENCY_UNMET"


@pytest.mark.spec("RM-RELEASE-R029")
def test_an_external_requirement_off_the_index_is_unmet() -> None:
    fleet = [pkg("a", "1", "tunnel-manager>=3.6.0"), pkg("tunnel-manager", "3.6.0")]
    record = transition(
        transition(
            new_train("t", fleet, index={"python:tunnel-manager": ["3.6.0"]}), "order"
        ),
        "start",
    )
    record["packages"]["python:a"]["state"] = "SIGNED_OFF"
    assert record["packages"]["python:a"]["needs"][0]["package"] == "tunnel-manager"
    with pytest.raises(Refusal) as refused:
        transition(
            record,
            "begin_publish",
            "python:a",
            Facts(candidates={"python:a": "SIGNED_OFF"}),
        )
    assert refused.value.code == "RELEASE_DEPENDENCY_UNMET"
    ok = Facts(
        candidates={"python:a": "SIGNED_OFF"},
        index={"python:tunnel-manager": ["3.6.0"]},
    )
    assert (
        transition(record, "begin_publish", "python:a", ok)["packages"]["python:a"][
            "state"
        ]
        == "PUBLISHING"
    )


def test_the_ontology_declares_the_same_machine() -> None:
    text = (
        Path(machine.__file__).parents[1] / "ontology" / "release_train.ttl"
    ).read_text()

    def camel(word: str) -> str:
        return "".join(part.capitalize() for part in word.lower().split("_"))

    edges = set(
        re.findall(
            r"kg:fromState rt:(\w+) ;\s+kg:toState rt:(\w+) ;\s+kg:firedBy rt:(\w+)Event",
            text,
        )
    )
    expected = {
        (f"{scope}{camel(s)}", f"{scope}{camel(t)}", camel(e))
        for scope, table in (
            ("Train", machine.TRAIN_TABLE),
            ("Package", machine.PACKAGE_TABLE),
        )
        for (s, e), t in table.items()
    }
    assert edges == expected
    for scope, states in (
        ("Train", machine.TRAIN_STATES),
        ("Package", machine.PACKAGE_STATES),
    ):
        for state in states:
            assert f"rt:{scope}{camel(state)} a owl:Class" in text
    assert all(code in text for code in CODES)
