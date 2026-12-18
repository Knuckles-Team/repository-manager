"""RM-RELEASE-R030 to R032: the train drives the candidate machine, orders propagation, and runs from the CLI."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from repository_manager.cli_commands.release_train import run_release_train_cli
from repository_manager.release_train import candidate, service, store
from repository_manager.release_train.refusal import Refusal

CM, TM = "python:container-manager-mcp", "python:tunnel-manager"


def make_repo(root: Path, identifier: str, pyproject: str) -> None:
    path = root / identifier
    path.mkdir(parents=True)
    (path / "pyproject.toml").write_text(pyproject)
    env = ["-c", "user.name=t", "-c", "user.email=t@example.test"]
    subprocess.run(["git", "init", "-q", "-b", "main", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "add", "pyproject.toml"], check=True)
    subprocess.run(
        ["git", "-C", str(path), *env, "commit", "-q", "-m", "init"], check=True
    )
    subprocess.run(
        ["git", "-C", str(path), "update-ref", "refs/remotes/origin/main", "HEAD"],
        check=True,
    )


def project(name: str, version: str, *deps: str) -> str:
    listed = ", ".join(f'"{d}"' for d in deps)
    return f'[project]\nname = "{name}"\nversion = "{version}"\ndependencies = [{listed}]\n'


@pytest.fixture
def fleet(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "ws"
    make_repo(
        root,
        "connectors/container-manager-mcp",
        project("container-manager-mcp", "2.0.0", "tunnel-manager>=3.6.0"),
    )
    make_repo(root, "connectors/tunnel-manager", project("tunnel-manager", "3.6.0"))
    manifest = tmp_path / "workspace.yml"
    manifest.write_text(
        "repositories: []\nsubdirectories:\n  connectors:\n    repositories:\n"
        "    - url: https://example.test/org/container-manager-mcp.git\n"
        "    - url: https://example.test/org/tunnel-manager.git\n"
        "maintenance:\n  phases:\n  - phase: 9\n    name: Agents\n    bulk_bump: true\n"
    )
    return manifest, root


def index_with(**versions: list[str]):
    return lambda ids: ({i: versions.get(i.split(":", 1)[1], []) for i in ids}, {})


@pytest.mark.spec("RM-RELEASE-R031")
def test_the_order_command_prints_the_computed_order_and_fails_a_bulk_phase(
    fleet: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    manifest, root = fleet
    assert run_release_train_cli(["order", "-f", str(manifest), "-w", str(root)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["layers"] == [[TM], [CM]]
    assert (
        "tunnel-manager>=3.6.0" in report["phase_findings"][0]
        and report["phases_redundant"]
    )


@pytest.mark.spec("RM-RELEASE-R031")
def test_plan_refuses_phases_that_contradict_the_order(
    fleet: tuple[Path, Path], tmp_path: Path
) -> None:
    manifest, root = fleet
    with pytest.raises(Refusal) as refused:
        service.plan_train(
            "t1", manifest, root, index=index_with(), state_root=tmp_path / "state"
        )
    assert refused.value.code == "PHASE_ORDER_VIOLATION"


@pytest.mark.spec("RM-RELEASE-R032")
def test_a_train_publishes_a_package_only_after_its_dependency(
    fleet: tuple[Path, Path], tmp_path: Path
) -> None:
    manifest, root = fleet
    manifest.write_text(manifest.read_text().split("maintenance:")[0])
    state = tmp_path / "state"
    sent: list[tuple[str, str]] = []

    def drive(record: Path, event: str, **_: object) -> str:
        sent.append((record.name, event))
        return "ok"

    def candidate_is(package: str, value: str) -> None:
        file = service.candidate_path("t1", package, state)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps({"state": value}))

    record = service.plan_train(
        "t1",
        manifest,
        root,
        index=index_with(**{"tunnel-manager": ["3.5.3"]}),
        state_root=state,
    )
    assert record["order"] == [[TM], [CM]]

    def go(event: str, package: str | None = None):
        return service.advance_train(
            "t1",
            event,
            package,
            state_root=state,
            index=index_with(**{"tunnel-manager": ["3.5.3"]}),
            drive=drive,
        )

    go("start")
    for package in (CM, TM):
        candidate_is(package, "EVIDENCED")
        go("seal_candidate", package)
        candidate_is(package, "SIGNED_OFF")
        go("sign_off", package)
    with pytest.raises(Refusal) as refused:
        go("begin_publish", CM)
    assert (
        refused.value.code == "RELEASE_DEPENDENCY_UNMET"
        and "tunnel-manager>=3.6.0" in refused.value.detail
    )
    assert sent == []
    go("begin_publish", TM)
    assert sent == [("python_tunnel-manager.candidate.json", "begin_publish")]
    candidate_is(TM, "PUBLISHED")
    go("confirm_published", TM)
    go("begin_publish", CM)
    candidate_is(CM, "PUBLISHED")
    go("confirm_published", CM)
    assert go("finish")["state"] == "COMPLETE"
    assert store.load(store.path_of("t1", state))["state"] == "COMPLETE"


@pytest.mark.spec("RM-RELEASE-R030")
def test_interrupt_drives_the_candidate_first_and_a_rerun_publishes_again(
    fleet: tuple[Path, Path], tmp_path: Path
) -> None:
    manifest, root = fleet
    manifest.write_text(manifest.read_text().split("maintenance:")[0])
    state = tmp_path / "state"
    service.plan_train("t1", manifest, root, index=index_with(), state_root=state)
    record = store.load(store.path_of("t1", state))
    record["state"] = "RUNNING"
    record["packages"][TM]["state"] = "PUBLISHING"
    store.save(store.path_of("t1", state), record)
    file = service.candidate_path("t1", TM, state)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({"state": "PUBLISHING"}))
    calls: list[str] = []

    def drive(path: Path, event: str, **_: object) -> str:
        calls.append(event)
        path.write_text(json.dumps({"state": "SIGNED_OFF"}))
        return "SIGNED_OFF"

    after = service.advance_train("t1", "interrupt", TM, state_root=state, drive=drive)
    assert calls == ["interrupt"] and after["packages"][TM]["state"] == "INTERRUPTED"
    service.advance_train(
        "t1", "begin_publish", TM, state_root=state, drive=drive, index=index_with()
    )
    assert calls == ["interrupt", "begin_publish"]


@pytest.mark.spec("RM-RELEASE-R030")
def test_a_refusal_of_the_candidate_machine_leaves_the_train_unchanged(
    fleet: tuple[Path, Path], tmp_path: Path
) -> None:
    manifest, root = fleet
    manifest.write_text(manifest.read_text().split("maintenance:")[0])
    state = tmp_path / "state"
    service.plan_train("t1", manifest, root, index=index_with(), state_root=state)
    record = store.load(store.path_of("t1", state))
    record["state"] = "RUNNING"
    record["packages"][TM]["state"] = "SIGNED_OFF"
    store.save(store.path_of("t1", state), record)
    file = service.candidate_path("t1", TM, state)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({"state": "SIGNED_OFF"}))

    def drive(*_: object, **__: object) -> str:
        raise Refusal("CANDIDATE_REFUSED", "NOT_TESTED_BYTES: no files")

    with pytest.raises(Refusal) as refused:
        service.advance_train(
            "t1", "begin_publish", TM, state_root=state, drive=drive, index=index_with()
        )
    assert refused.value.code == "CANDIDATE_REFUSED"
    assert (
        store.load(store.path_of("t1", state))["packages"][TM]["state"] == "SIGNED_OFF"
    )


@pytest.mark.spec("RM-RELEASE-R030")
def test_the_candidate_driver_calls_the_hook_cli_and_maps_a_refusal(
    tmp_path: Path,
) -> None:
    seen: list[list[str]] = []

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        seen.append(argv)
        if "interrupt" in argv:
            return subprocess.CompletedProcess(
                argv, 1, "release-state: REFUSED ILLEGAL_TRANSITION: no edge\n", ""
            )
        return subprocess.CompletedProcess(argv, 0, "release-state: PUBLISHING\n", "")

    record = tmp_path / "c.json"
    state = candidate.advance(
        record,
        "begin_publish",
        evidence=tmp_path / "e.json",
        files=[tmp_path / "a.whl"],
        run=run,
    )
    assert state == "PUBLISHING"
    assert (
        seen[0][:3] == ["pipelines-hook", "release-state", "advance"]
        and "--event" in seen[0]
        and str(tmp_path / "a.whl") == seen[0][-1]
    )
    with pytest.raises(Refusal) as refused:
        candidate.advance(record, "interrupt", run=run)
    assert (
        refused.value.code == "CANDIDATE_REFUSED"
        and "ILLEGAL_TRANSITION" in refused.value.detail
    )
    assert candidate.record_state(tmp_path / "missing.json") is None
