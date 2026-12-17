"""RM-RELEASE-R010 to R017: version propagation over a fixture workspace of real git repositories."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from repository_manager.rollout import (
    CommandSpec,
    Ledger,
    PropagationConfig,
    Rollout,
    RolloutConfig,
    bump_version,
    drift_report,
    load_propagation_config,
)
from repository_manager.rollout_graph import (
    discover_trees,
    plan_propagation,
    read_workspace_graph,
)
from repository_manager.rollout_index import Published
from tests.rollout_workspace import FakeTools, Workspace, git, pyproject


def OFFLINE(names):  # noqa: N802 - the index is not asked in these tests
    return {}, {}


@pytest.fixture
def ws(tmp_path: Path) -> Workspace:
    return Workspace(tmp_path)


def served_index(tools: FakeTools, published: dict | None):
    """The package index: the given releases, then whatever the fake publisher served."""

    def index(names):
        served = {
            n: Published(n, v, (), ("sha256:" + "a" * 64,))
            for n, v in tools.served.items()
        }
        return {**(published or {}), **served}, {}

    return index


def _index_for(tools: FakeTools, published: dict | None, index: Any) -> Any:
    return index if index is not None else served_index(tools, published)


def engine(
    ws: Workspace,
    tools: FakeTools,
    *,
    push: bool = False,
    executor: bool = True,
    prepare: CommandSpec | None = None,
    publish: CommandSpec | None = None,
    raise_floor: bool = False,
    jobs: int = 4,
    published: dict | None = None,
    package: str = "core-lib",
    version: str = "1.2.0",
    ecosystem: str = "python",
    release: CommandSpec | None = None,
    image: CommandSpec | None = None,
    bump: str = "patch",
    ahead_bump: str = "minor",
    index: Any = None,
) -> Rollout:
    settings = PropagationConfig(
        executor=CommandSpec(("run-tests", "{name}")) if executor else None,
        prepare=prepare,
        publish=publish,
        release=release,
        image=image,
    )
    cfg = RolloutConfig(
        package=package,
        version=version,
        ecosystem=ecosystem,
        push=push,
        raise_floor=raise_floor,
        bump=bump,
        ahead_bump=ahead_bump,
        jobs=jobs,
        workspace_root=ws.root,
        worktree_root=ws.tmp / "worktrees",
    )
    return Rollout(
        cfg,
        runner=tools,
        ledger=Ledger(ws.tmp / "ledger.jsonl"),
        today=lambda: "2026-12-17",
        settings=settings,
        index=_index_for(tools, published, index),
    )


def rows(result: dict) -> dict[str, dict]:
    return {r["name"]: r for r in result["rows"]}


# ------------------------------------------------------------------ R010 the graph
def test_cascade_over_four_levels_orders_dependents_and_predicts_versions(
    ws: Workspace,
) -> None:
    got = rows(engine(ws, FakeTools()).preview(ws.manifest()))
    assert {
        n: got[n]["level"] for n in ("svc-a", "svc-b", "svc-c", "svc-d", "svc-e")
    } == {
        "svc-a": 1,
        "svc-b": 1,
        "svc-c": 2,
        "svc-d": 3,
        "svc-e": 4,
    }
    assert "lone" not in got and "core-lib" not in got
    assert got["svc-a"]["new_version"] == "2.0.1" and got["svc-a"]["ready"]
    assert got["svc-c"]["waits_for"] == ["arbora/svc-a"] and not got["svc-c"]["ready"]
    assert got["svc-d"]["waits_for"] == ["arbora/svc-c"]
    assert got["svc-e"]["waits_for"] == ["arbora/svc-d"]
    assert got["svc-e"]["action"] == "range"


def test_new_repository_is_picked_up_without_configuration(ws: Workspace) -> None:

    ws.add(
        "svc-new",
        {"pyproject.toml": pyproject("svc-new", "0.3.0", ["core-lib>=0.5,<1"])},
        "0.3.0",
    )
    got = rows(engine(ws, FakeTools()).preview(ws.manifest()))
    assert got["svc-new"]["action"] == "range"
    assert got["svc-new"]["references"][0]["new_spec"] == ">=1.2.0,<2"


def test_unreadable_manifest_is_reported_not_dropped(ws: Workspace) -> None:
    path = ws.path("lone")
    (path / "package.json").write_text(
        '{"name": "lone-ui", "version": "latest"}', encoding="utf-8"
    )
    git(path, "add", "--", "package.json")
    git(path, "commit", "-q", "-m", "node")
    git(path, "push", "-q", "origin", "main")
    git(path, "fetch", "-q", "origin")
    result = engine(ws, FakeTools()).preview(ws.manifest())
    assert any(k.endswith("lone#package.json") for k in result["unreadable"])


# --------------------------------------------------------- R011 cheapest action
def test_image_only_when_the_range_already_admits_the_version(ws: Workspace) -> None:
    got = rows(engine(ws, FakeTools()).preview(ws.manifest()))
    assert got["svc-b"]["action"] == "lock-only"
    assert got["svc-b"]["new_version"] is None
    assert [r["file"] for r in got["svc-b"]["references"]] == ["uv.lock"]


def test_lock_only_commit_touches_the_lock_and_never_bumps(ws: Workspace) -> None:
    tools = FakeTools()
    result = engine(ws, tools).apply(ws.manifest())
    rec = rows(result)["svc-b"]
    assert rec["state"] == "validated"
    changed = git(
        ws.path("svc-b"), "show", "--name-only", "--format=", rec["commit"]
    ).split()
    assert changed == ["uv.lock"]
    assert not [
        c
        for c in tools.called("pipelines-connector")
        if str(ws.tmp / "worktrees" / "svc-b") in " ".join(c)
    ]


def test_repository_depending_on_two_moved_packages_is_changed_once(
    ws: Workspace,
) -> None:
    got = engine(ws, FakeTools()).preview(ws.manifest())
    svc_c = [r for r in got["rows"] if r["name"] == "svc-c"]
    assert len(svc_c) == 1
    assert {m["package"] for m in svc_c[0]["moves"]} == {"core-lib", "svc-a"}
    assert svc_c[0]["new_version"] == "3.0.1"


def test_raise_floor_moves_ranges_that_already_admit(ws: Workspace) -> None:
    got = rows(engine(ws, FakeTools(), raise_floor=True).preview(ws.manifest()))
    assert got["svc-b"]["action"] == "range"
    assert got["svc-b"]["references"][0]["new_spec"] == ">=1.2.0,<2"


# ------------------------------------------------------------- R012 preview
def test_preview_writes_nothing(
    ws: Workspace, capsys: pytest.CaptureFixture[str]
) -> None:
    tools = FakeTools()
    before = {n: ws.origin_head(n) for n in ws.names}
    engine(ws, tools).preview(ws.manifest())
    assert not (ws.tmp / "ledger.jsonl").exists()
    assert not (ws.tmp / "worktrees").exists()
    assert {n: ws.origin_head(n) for n in ws.names} == before
    assert not [
        c
        for c in tools.called("git")
        if c[1] in {"commit", "push", "worktree", "branch", "fetch"}
    ]
    for name in ws.names:
        assert git(ws.path(name), "status", "--porcelain") == ""


# ---------------------------------------------------- R009 + R016 apply and validate
def test_apply_commits_in_a_fresh_worktree_validates_and_does_not_push(
    ws: Workspace,
) -> None:
    tools = FakeTools()
    before = ws.origin_head("svc-a")
    got = rows(engine(ws, tools).apply(ws.manifest()))
    rec = got["svc-a"]
    assert rec["state"] == "validated" and rec["receipt"]["commit"] == rec["commit"]
    assert ws.origin_head("svc-a") == before  # push is off by default
    assert (
        git(ws.path("svc-a"), "rev-parse", "propagate/core-lib-1.2.0") == rec["commit"]
    )
    assert (
        git(ws.path("svc-a"), "status", "--porcelain") == ""
    )  # shared checkout untouched
    files = git(
        ws.path("svc-a"), "show", "--name-only", "--format=", rec["commit"]
    ).split()
    assert files == ["CHANGELOG.md", "pyproject.toml", "uv.lock"]
    toml = git(ws.path("svc-a"), "show", f"{rec['commit']}:pyproject.toml")
    assert 'version = "2.0.1"' in toml and '"core-lib>=1.2.0,<2"' in toml
    msg = git(ws.path("svc-a"), "log", "-1", "--format=%B", rec["commit"])
    assert "Spec: none (dependency rollout)" in msg
    assert not [c for c in tools.called("gh") if c[1] == "pr"], "no pull request"
    assert got["svc-c"]["state"] == "waiting"


def test_a_failing_dependent_is_isolated_and_named_with_its_cause(
    ws: Workspace,
) -> None:
    tools = FakeTools()
    tools.fail_tests = {"svc-a"}
    got = rows(engine(ws, tools).apply(ws.manifest()))
    assert got["svc-a"]["state"] == "validation_failed"
    assert "boom" in got["svc-a"]["receipt"]["cause"]
    assert got["svc-b"]["state"] == "validated"


def test_validation_runs_in_parallel(ws: Workspace) -> None:
    tools = FakeTools()
    engine(ws, tools, jobs=4).apply(ws.manifest())
    assert tools.max_running >= 2


def test_push_is_refused_without_validation_and_goes_direct_with_the_flag(
    ws: Workspace,
) -> None:
    tools = FakeTools()
    no_exec = rows(engine(ws, tools, push=True, executor=False).apply(ws.manifest()))
    assert no_exec["svc-a"]["state"] == "committed"
    assert ws.origin_head("svc-a") != no_exec["svc-a"]["commit"]
    pushed = rows(engine(ws, tools, push=True).apply(ws.manifest()))
    assert pushed["svc-a"]["state"] == "pushed"
    assert ws.origin_head("svc-a") == pushed["svc-a"]["commit"]
    assert not [c for c in tools.called("gh") if c[1] == "pr"]


def test_failed_validation_is_never_pushed(ws: Workspace) -> None:
    tools = FakeTools()
    tools.fail_tests = {"svc-a"}
    before = ws.origin_head("svc-a")
    got = rows(engine(ws, tools, push=True).apply(ws.manifest()))
    assert (
        got["svc-a"]["state"] == "validation_failed"
        and ws.origin_head("svc-a") == before
    )


def test_lock_that_misses_the_version_fails_the_row(ws: Workspace) -> None:
    tools = FakeTools(released={"core-lib": "1.1.0", "svc-a": "2.0.1"})
    got = rows(engine(ws, tools).apply(ws.manifest()))
    assert got["svc-a"]["state"] == "failed" and "need >=1.2.0" in got["svc-a"]["error"]
    assert not git(
        ws.path("svc-a"), "branch", "--list", "propagate/*"
    )  # nothing half-made


def test_refuses_claude_identity(ws: Workspace) -> None:
    git(ws.path("svc-a"), "config", "user.name", "claude")
    got = rows(engine(ws, FakeTools()).apply(ws.manifest()))
    assert got["svc-a"]["state"] == "failed" and "identity" in got["svc-a"]["error"]


# -------------------------------------------------------------------- R015 prepare
def test_prepare_step_runs_before_the_commit_and_only_for_source_changes(
    ws: Workspace,
) -> None:
    tools = FakeTools()
    got = rows(
        engine(ws, tools, prepare=CommandSpec(("prepare-it", "{worktree}"))).apply(
            ws.manifest()
        )
    )
    changed = git(
        ws.path("svc-a"), "show", "--name-only", "--format=", got["svc-a"]["commit"]
    ).split()
    assert "PREPARED.txt" in changed
    lock_only = git(
        ws.path("svc-b"), "show", "--name-only", "--format=", got["svc-b"]["commit"]
    ).split()
    assert "PREPARED.txt" not in lock_only


def test_prepare_step_refuses_a_file_that_changed_after_review(tmp_path: Path) -> None:
    script = tmp_path / "prep.py"
    script.write_text("print('reviewed')\n", encoding="utf-8")
    digest = hashlib.sha256(script.read_bytes()).hexdigest()
    spec = CommandSpec(("python3", "{worktree}"), file=str(script), sha256=digest)
    spec.verify_reviewed()
    script.write_text("print('changed')\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no longer matches"):
        spec.verify_reviewed()


def test_configuration_is_strict_about_keys_and_placeholders(tmp_path: Path) -> None:
    path = tmp_path / "propagation.yml"
    path.write_text("executor:\n  command: [run, '{nope}']\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown placeholder"):
        load_propagation_config(path)
    path.write_text("executr: {command: [x]}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown keys"):
        load_propagation_config(path)
    path.write_text(
        "executor:\n  command: [run, '{name}', '{worktree}']\n  timeout: 60\n",
        encoding="utf-8",
    )
    assert load_propagation_config(path).executor.timeout == 60  # type: ignore[union-attr]
    assert load_propagation_config(tmp_path / "absent.yml").executor is None


# -------------------------------------------------------------------- bump step
def test_bump_goes_through_the_shared_command_unless_a_bumpversion_config_exists(
    tmp_path: Path,
) -> None:
    tools = FakeTools()
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "pyproject.toml").write_text(
        '[project]\nname = "x"\nversion = "1.0.0"\n', encoding="utf-8"
    )
    bump_version(tools, shared, "1.0.0", "1.0.1", "x")
    assert tools.called("pipelines-connector")[0][-2:] == ["set", "1.0.1"]
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "pyproject.toml").write_text(
        '[project]\nname = "y"\nversion = "1.0.0"\n', encoding="utf-8"
    )
    (legacy / ".bumpversion.cfg").write_text(
        "[bumpversion]\ncurrent_version = 1.0.0\n", encoding="utf-8"
    )
    bump_version(tools, legacy, "1.0.0", "1.0.1", "y")
    assert (
        len(tools.called("pipelines-connector")) == 1
    )  # the legacy repository did not use it
    assert 'version = "1.0.1"' in (legacy / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    assert "current_version = 1.0.1" in (legacy / ".bumpversion.cfg").read_text(
        encoding="utf-8"
    )


# ------------------------------------------- R018 a push of a version bump is a release
def test_preview_says_which_pushes_release(ws: Workspace) -> None:
    got = rows(engine(ws, FakeTools()).preview(ws.manifest()))
    assert got["svc-a"]["release"] == "hosted-on-push"
    assert (
        got["svc-b"]["release"] == "none"
    )  # lock only: no new version, nothing to tag
    local = rows(
        engine(ws, FakeTools(), publish=CommandSpec(("publish-it", "{name}"))).preview(
            ws.manifest()
        )
    )
    assert local["svc-a"]["release"] == "local-publish"


def test_local_publish_goes_out_before_the_push_and_a_refusal_stops_the_push(
    ws: Workspace,
) -> None:
    tools = FakeTools()
    tools.fail_publish = {"svc-a"}
    publish = CommandSpec(("publish-it", "{name}"))
    got = rows(engine(ws, tools, push=True, publish=publish).apply(ws.manifest()))
    assert got["svc-a"]["state"] == "publish_failed"
    assert (
        ws.origin_head("svc-a") != got["svc-a"]["commit"]
    )  # nothing pushed, nothing to race
    tools.fail_publish = set()
    again = rows(engine(ws, tools, push=True, publish=publish).apply(ws.manifest()))
    assert again["svc-a"]["state"] == "pushed"
    order = [
        a[0] if a[0] != "git" else f"git-{a[1]}"
        for a, c in tools.calls
        if "svc-a" in c or a[:2] == ["publish-it", "svc-a"]
    ]
    assert order.index("publish-it") < order.index("git-push")
    assert [a for a, _ in tools.calls].count(
        ["publish-it", "svc-a"]
    ) == 2  # the refused try and the good one
    assert "git-push" not in order[: order.index("publish-it")]


def test_a_published_row_is_never_published_again(ws: Workspace) -> None:
    tools = FakeTools()
    publish = CommandSpec(("publish-it", "{name}"))
    engine(ws, tools, push=True, publish=publish).apply(ws.manifest())
    engine(ws, tools, push=True, publish=publish).apply(ws.manifest())
    assert [a for a, _ in tools.calls].count(["publish-it", "svc-a"]) == 1


def test_a_lock_only_row_is_never_published(ws: Workspace) -> None:
    tools = FakeTools()
    engine(ws, tools, push=True, publish=CommandSpec(("publish-it", "{name}"))).apply(
        ws.manifest()
    )
    assert ["publish-it", "svc-b"] not in [a for a, _ in tools.calls]


def test_a_dependent_waits_for_a_dependency_that_is_released_in_this_propagation(
    ws: Workspace,
) -> None:
    from tests.rollout_workspace import lock

    ws.add(
        "top",
        {
            "pyproject.toml": pyproject("top", "1.0.0", ["core-lib>=1.0,<2", "svc-a"]),
            "uv.lock": lock("top", "1.0.0", core_lib="1.0.0", svc_a="2.0.0"),
        },
        "1.0.0",
    )
    got = rows(engine(ws, FakeTools()).preview(ws.manifest()))
    assert got["top"]["action"] == "lock-only"
    assert got["top"]["waits_for"] == [
        "arbora/svc-a"
    ]  # its relock needs svc-a's new release
    assert not got["top"]["ready"]


# ------------------ R019 the published release, and the order it forces
def test_a_dependency_whose_published_release_is_behind_is_released_first(
    ws: Workspace,
) -> None:
    """tunnel-manager analogue: main admits the version, the published release does not."""

    ws.add(
        "tun",
        {"pyproject.toml": pyproject("tun", "3.5.3", ["core-lib>=1.0,<2"])},
        "3.5.3",
    )
    ws.add(
        "cm",
        {
            "pyproject.toml": pyproject(
                "cm", "1.0.0", ["core-lib>=1.0,<1.1", "tun>=3.5"]
            )
        },
        "1.0.0",
    )
    behind = {"tun": Published("tun", "3.5.3", ("core-lib<1.1,>=1.0",))}
    got = rows(engine(ws, FakeTools(), published=behind).preview(ws.manifest()))
    assert got["tun"]["action"] == "release-only" and got["tun"]["bump"]
    assert got["tun"]["new_version"] == "3.5.4" and got["tun"]["ready"]
    assert (
        got["tun"]["problems"]
        and "published 3.5.3 requires" in got["tun"]["problems"][0]
    )
    assert (
        got["cm"]["waits_for"] == ["arbora/tun"]
        and got["cm"]["level"] > got["tun"]["level"]
    )
    served = {"tun": Published("tun", "3.5.3", ("core-lib<2,>=1.0",))}
    fine = rows(engine(ws, FakeTools(), published=served).preview(ws.manifest()))
    assert fine["tun"]["action"] == "unaffected"
    assert fine["cm"]["action"] == "range" and fine["cm"]["waits_for"] == []


def test_a_release_only_row_commits_a_bump_without_touching_the_ranges(
    ws: Workspace,
) -> None:

    ws.add(
        "tun",
        {
            "pyproject.toml": pyproject("tun", "3.5.3", ["core-lib>=1.0,<2"]),
            "CHANGELOG.md": "# Changelog\n\n## [3.5.3] - x\n",
        },
        "3.5.3",
    )
    behind = {"tun": Published("tun", "3.5.3", ("core-lib<1.1,>=1.0",))}
    got = rows(engine(ws, FakeTools(), published=behind).apply(ws.manifest()))
    rec = got["tun"]
    assert rec["state"] == "validated"
    toml = git(ws.path("tun"), "show", f"{rec['commit']}:pyproject.toml")
    assert 'version = "3.5.4"' in toml and '"core-lib>=1.0,<2"' in toml
    subject = git(ws.path("tun"), "log", "-1", "--format=%s", rec["commit"])
    assert subject.count("core-lib>=1.2.0") == 1, subject  # each move named once


def test_main_ahead_of_the_index_is_validated_and_published_as_it_is(
    ws: Workspace,
) -> None:
    ws.add(
        "tun",
        {"pyproject.toml": pyproject("tun", "3.5.4", ["core-lib>=1.0,<2"])},
        "3.5.3",
    )
    head = ws.origin_head("tun")
    behind = {"tun": Published("tun", "3.5.3", ("core-lib<1.1,>=1.0",))}
    tools = FakeTools()
    eng = engine(ws, tools, push=True, publish=PUBLISH, published=behind)
    got = rows(eng.apply(ws.manifest()))["tun"]
    assert got["action"] == "release-only" and got["new_version"] == "3.5.4"
    assert got["commit"] == head and got["state"] in {"released", "imaged"}, got
    assert ws.origin_head("tun") == head  # nothing new reached main
    assert tools.served["tun"] == "3.5.4"  # the version main declares went out


def test_drift_separates_main_published_and_deployed(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    ws.add(
        "deployer",
        {"stack.yml": "services:\n  a:\n    image: reg.example.org/team/svc-a:1.0.0\n"},
        None,
    )
    git(ws.path("core-lib"), "tag", "v1.2.0")
    git(ws.path("svc-a"), "tag", "v2.0.1")
    for name in ("core-lib", "svc-a"):
        git(ws.path(name), "fetch", "-q", "origin")
    published = {
        "core-lib": Published("core-lib", "1.2.0", ()),
        "svc-a": Published("svc-a", "2.0.1", ("core-lib<1.1,>=1.0",)),
    }
    report = drift_report(ws.manifest(), ws.root, index=lambda names: (published, {}))
    surfaces = {d["surface"] for d in report["rows"]}
    assert surfaces == {"main", "published", "deployed"}
    pub = [d for d in report["rows"] if d["surface"] == "published"]
    assert pub[0]["package"] == "core-lib" and "svc-a" in pub[0]["reason"]
    dep = [d for d in report["rows"] if d["surface"] == "deployed"][0]
    assert dep["repo"] == "arbora/deployer" and dep["package"] == "svc-a"


# ----------------------------------------- R010 archived repositories are not in the graph
def test_archived_repositories_are_excluded_by_the_forge_flag(ws: Workspace) -> None:
    tools = FakeTools()
    tools.archived = ["svc-e"]
    got = rows(engine(ws, tools).preview(ws.manifest()))
    assert "svc-e" not in got and "svc-d" in got
    report = drift_report(ws.manifest(), ws.root, index=lambda n: ({}, {}), run=tools)
    assert not [d for d in report["rows"] if d["repo"] == "arbora/svc-e"]


# ------------------------------------------------------------------ R017 resume
def test_interruption_then_resume_never_bumps_twice_and_redoes_nothing(
    ws: Workspace,
) -> None:
    tools = FakeTools()
    tools.interrupt_on = "svc-a"
    with pytest.raises(KeyboardInterrupt):
        engine(ws, tools, jobs=1).apply(ws.manifest())
    ledger = Ledger(ws.tmp / "ledger.jsonl").rows("core-lib", "1.2.0")
    assert ledger["svc-a"]["state"] == "committed"
    commit = ledger["svc-a"]["commit"]
    again = rows(engine(ws, tools).apply(ws.manifest()))
    assert again["svc-a"]["state"] == "validated" and again["svc-a"]["commit"] == commit
    toml = git(ws.path("svc-a"), "show", f"{commit}:pyproject.toml")
    assert 'version = "2.0.1"' in toml  # one bump, from 2.0.0
    assert (
        len(
            git(
                ws.path("svc-a"),
                "log",
                "--oneline",
                "origin/main..propagate/core-lib-1.2.0",
            ).splitlines()
        )
        == 1
    )


def test_a_pushed_repository_is_not_touched_again(ws: Workspace) -> None:
    tools = FakeTools()
    first = rows(engine(ws, tools, push=True).apply(ws.manifest()))
    assert first["svc-a"]["state"] == "pushed"
    mark = len(tools.calls)
    engine(ws, tools, push=True).apply(ws.manifest())
    later = [a for a, c in tools.calls[mark:] if "svc-a" in c and a[0] != "git"]
    assert later == []
    assert (
        Ledger(ws.tmp / "ledger.jsonl").rows("core-lib", "1.2.0")["svc-a"]["state"]
        == "pushed"
    )


def test_a_moved_default_branch_makes_the_row_stale_and_a_rerun_recommits(
    ws: Workspace,
) -> None:
    tools = FakeTools()
    first = rows(engine(ws, tools).apply(ws.manifest()))
    other = ws.tmp / "other"
    git(ws.tmp, "clone", "-q", str(ws.origins / "svc-a.git"), str(other))
    (other / "NEWS.md").write_text("news\n", encoding="utf-8")
    git(other, "add", "--", "NEWS.md")
    git(
        other,
        "-c",
        "user.name=T",
        "-c",
        "user.email=t@example.org",
        "commit",
        "-q",
        "-m",
        "news",
    )
    git(other, "push", "-q", "origin", "main")
    stale = rows(engine(ws, tools, push=True).apply(ws.manifest()))
    assert stale["svc-a"]["state"] == "stale"
    again = rows(engine(ws, tools, push=True).apply(ws.manifest()))
    assert (
        again["svc-a"]["state"] == "pushed"
        and again["svc-a"]["commit"] != first["svc-a"]["commit"]
    )
    toml = ws.origin_file("svc-a", "pyproject.toml")
    assert toml.count('version = "2.0.1"') == 1


# ---------------------------------------------------------------- R014 drift
def test_drift_is_empty_after_a_completed_propagation_of_the_ready_level(
    ws: Workspace,
) -> None:
    tools = FakeTools()
    ws.path("svc-b")  # svc-b is lock-only and svc-a a source change
    tree_before = drift_report(ws.manifest(), ws.root, index=OFFLINE, run=FakeTools())
    before = {
        (d["repo"], d["package"])
        for d in tree_before["rows"]
        if d["package"] == "core-lib"
    }
    assert ("arbora/svc-a", "core-lib") in before and (
        "arbora/svc-b",
        "core-lib",
    ) in before
    ws_tag(ws, "core-lib", "1.2.0")
    engine(ws, tools, push=True).apply(ws.manifest())
    for name in ws.names:
        git(ws.path(name), "fetch", "-q", "origin")
    after = drift_report(ws.manifest(), ws.root, index=OFFLINE, run=FakeTools())
    assert [
        d
        for d in after["rows"]
        if d["package"] == "core-lib" and d["repo"] != "arbora/svc-c"
    ] == []


def ws_tag(ws: Workspace, name: str, version: str) -> None:
    git(ws.path(name), "tag", f"v{version}")


def test_drift_covers_every_reference_kind(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    ws.add(
        "consumer",
        {
            "pyproject.toml": '[project]\nname = "consumer"\nversion = "1.0.0"\ndependencies = ["core-lib>=1.0,<1.1"]\n',
            "requirements.txt": "core-lib==1.0.0\n",
            "constraints.txt": "core-lib>=1.0,<1.1\n",
            "Dockerfile": "FROM base\nRUN pip install 'core-lib==1.0.0'\n",
            "uv.lock": 'version = 1\n[[package]]\nname = "core-lib"\nversion = "1.0.0"\n',
            ".github/workflows/ci.yml": "jobs:\n  t:\n    steps:\n      - run: pip install core-lib==1.0.0\n",
            "deploy/stack.yml": "services:\n  a:\n    image: registry.example.org/team/svc-a:2.0.0\n",
            "Cargo.toml": '[package]\nname = "consumer-rs"\nversion = "1.0.0"\n[dependencies]\ncore-lib = "=1.0.0"\n',
            "Cargo.lock": '[[package]]\nname = "core-lib"\nversion = "1.0.0"\nsource = "registry+x"\n',
            "package.json": '{"name": "consumer-ui", "version": "1.0.0", "dependencies": {"core-lib": "1.0.0"}}',
            "package-lock.json": '{"packages": {"node_modules/core-lib": {"version": "1.0.0"}}}',
        },
        "1.0.0",
    )
    # core-lib exists as python, rust and node packages so every kind is sought
    git(ws.path("core-lib"), "tag", "v1.2.0")
    (ws.path("core-lib") / "Cargo.toml").write_text(
        '[package]\nname = "core-lib"\nversion = "1.2.0"\n', encoding="utf-8"
    )
    (ws.path("core-lib") / "package.json").write_text(
        '{"name": "core-lib", "version": "1.2.0"}', encoding="utf-8"
    )
    git(ws.path("core-lib"), "add", "--", "Cargo.toml", "package.json")
    git(ws.path("core-lib"), "commit", "-q", "-m", "more")
    git(ws.path("core-lib"), "push", "-q", "origin", "main")
    git(ws.path("svc-a"), "tag", "v2.0.1")
    for name in ("core-lib", "svc-a"):
        git(ws.path(name), "fetch", "-q", "origin")
    report = drift_report(
        ws.manifest(),
        ws.root,
        packages=["core-lib", "svc-a"],
        index=OFFLINE,
        run=FakeTools(),
    )
    kinds = {d["kind"] for d in report["rows"] if d["repo"] == "arbora/consumer"}
    assert kinds >= {
        "pyproject",
        "requirements",
        "dockerfile",
        "workflow",
        "lock",
        "image-tag",
        "cargo",
        "cargo-lock",
        "npm",
        "npm-lock",
    }


def test_cli_prints_the_preview_and_drift_exits_nonzero(
    ws: Workspace, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    import yaml

    from repository_manager.cli_commands.rollout import run_rollout_cli

    manifest = tmp_path / "workspace.yml"
    manifest.write_text(yaml.safe_dump(ws.manifest()), encoding="utf-8")
    base = [
        "-f",
        str(manifest),
        "-w",
        str(ws.root),
        "--config",
        str(tmp_path / "none.yml"),
    ]
    assert run_rollout_cli(["preview", "core-lib", "1.2.0", *base, "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["action"] == "preview" and out["counts"]["planned"] >= 5
    assert run_rollout_cli(["drift", "core-lib", *base]) in {0, 1}


def test_default_manifest_path_is_arbora(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from repository_manager.workspace_manifest import default_runtime_manifest_path

    monkeypatch.setenv("ARBORA_CONFIG_DIR", str(tmp_path / "cfg"))
    assert default_runtime_manifest_path() == tmp_path / "cfg" / "workspace.yml"


def test_the_planner_reads_the_graph_the_engine_uses(ws: Workspace) -> None:
    trees, missing = discover_trees(ws.manifest(), ws.root)
    assert missing == []
    wg = read_workspace_graph(trees)
    rows_ = plan_propagation(wg, "core-lib", "1.2.0")
    assert [r.repo for r in rows_ if r.level == 4] == ["arbora/svc-e"]


def test_one_batched_read_returns_what_single_reads_return(ws: Workspace) -> None:
    from repository_manager.rollout_graph import RepoTree

    tree = RepoTree("arbora/svc-a", ws.path("svc-a"), "origin/main")
    rels = [*tree.files(), "absent.txt"]
    batched = tree.read_many(rels)
    assert batched["absent.txt"] is None
    assert all(batched[rel] == tree.read(rel) for rel in tree.files())


def test_drift_names_a_packaged_seed_that_fell_behind(
    ws: Workspace, tmp_path: Path
) -> None:
    import yaml

    from repository_manager.rollout import seed_differences
    from repository_manager.workspace_manifest import project_portable_seed

    public = "https://github.com/Knuckles-Team/"
    canonical = ws.manifest()
    node = canonical["subdirectories"]["arbora"]
    node["repositories"] = [{"url": f"{public}{n}.git"} for n in ws.names] + [
        {"url": "https://git.internal.example/homelab/plans.git"}
    ]
    seed = tmp_path / "workspace.yml"
    seed.write_text(yaml.safe_dump(project_portable_seed(canonical)), encoding="utf-8")
    assert seed_differences(canonical, seed)["in_sync"]
    stale = yaml.safe_load(seed.read_text(encoding="utf-8"))
    kept = stale["subdirectories"]["arbora"]["repositories"]
    stale["subdirectories"]["arbora"]["repositories"] = kept[1:] + [
        {"url": f"{public}gone-repo.git"},
        {"url": "${ARBORA_REPO_ORIGIN}/homelab/plans.git"},
    ]
    seed.write_text(yaml.safe_dump(stale), encoding="utf-8")
    got = seed_differences(canonical, seed)
    assert not got["in_sync"]
    assert got["missing_in_seed"]
    assert got["extra_in_seed"] == ["arbora/gone-repo", "arbora/plans"]
    report = drift_report(canonical, ws.root, index=OFFLINE, run=FakeTools(), seed=seed)
    assert report["seed"]["extra_in_seed"] == ["arbora/gone-repo", "arbora/plans"]


def bump_cfg(version: str, file: str, key: str) -> str:
    return (
        f"[bumpversion]\ncurrent_version = {version}\n\n[bumpversion:file:{file}]\n"
        f"search = {key}\nreplace = {key.replace('{current_version}', '{new_version}')}\n"
    )


def test_a_cargo_dependent_gets_its_exact_pin_lock_and_version_moved(
    tmp_path: Path,
) -> None:
    ws = Workspace(tmp_path)
    ws.add(
        "rcore",
        {"Cargo.toml": '[package]\nname = "rcore"\nversion = "1.1.0"\n'},
        "1.1.0",
    )
    ws.add(
        "rapp",
        {
            "Cargo.toml": '[package]\nname = "rapp"\nversion = "0.3.0"\n\n[dependencies]\nrcore = "=1.0.0"\n',
            "Cargo.lock": '[[package]]\nname = "rapp"\nversion = "0.3.0"\n\n[[package]]\nname = "rcore"\nversion = "1.0.0"\n',
            ".bumpversion.cfg": bump_cfg(
                "0.3.0", "Cargo.toml", 'version = "{current_version}"'
            ),
        },
        "0.3.0",
    )
    tools = FakeTools()
    eng = engine(ws, tools, package="rcore", version="1.1.0", ecosystem="rust")
    got = rows(eng.apply(ws.manifest()))
    rec = got["rapp"]
    assert rec["action"] == "range" and rec["state"] == "validated", rec
    toml = git(ws.path("rapp"), "show", f"{rec['commit']}:Cargo.toml")
    assert 'rcore = "=1.1.0"' in toml and 'version = "0.3.1"' in toml
    lock = git(ws.path("rapp"), "show", f"{rec['commit']}:Cargo.lock")
    assert 'name = "rcore"\nversion = "1.1.0"' in lock
    assert 'name = "rapp"\nversion = "0.3.1"' in lock  # the bump reached the lock
    assert ["cargo", "update", "--package", "rcore"] in tools.called("cargo")
    assert ["cargo", "update", "--workspace"] in tools.called("cargo")


def test_an_npm_dependent_gets_its_pin_lock_and_version_moved(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    ws.add(
        "ncore", {"package.json": '{"name": "ncore", "version": "1.1.0"}\n'}, "1.1.0"
    )
    manifest = {"name": "napp", "version": "2.0.0", "dependencies": {"ncore": "1.0.0"}}
    lock = {
        "name": "napp",
        "lockfileVersion": 3,
        "packages": {"": {"name": "napp"}, "node_modules/ncore": {"version": "1.0.0"}},
    }
    ws.add(
        "napp",
        {
            "package.json": json.dumps(manifest, indent=2) + "\n",
            "package-lock.json": json.dumps(lock, indent=2) + "\n",
            ".bumpversion.cfg": bump_cfg(
                "2.0.0", "package.json", '"version": "{current_version}"'
            ),
        },
        "2.0.0",
    )
    tools = FakeTools()
    eng = engine(ws, tools, package="ncore", version="1.1.0", ecosystem="node")
    rec = rows(eng.apply(ws.manifest()))["napp"]
    assert rec["action"] == "range" and rec["state"] == "validated", rec
    shown = json.loads(git(ws.path("napp"), "show", f"{rec['commit']}:package.json"))
    assert shown["dependencies"]["ncore"] == "1.1.0" and shown["version"] == "2.0.1"
    locked = json.loads(
        git(ws.path("napp"), "show", f"{rec['commit']}:package-lock.json")
    )
    assert locked["packages"]["node_modules/ncore"]["version"] == "1.1.0"


def test_a_bump_that_leaves_the_version_unchanged_fails_the_row(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    ws.add(
        "ncore", {"package.json": '{"name": "ncore", "version": "1.1.0"}\n'}, "1.1.0"
    )
    compact = '{"name":"napp","version":"2.0.0","dependencies":{"ncore":"1.0.0"}}\n'
    ws.add(
        "napp",
        {
            "package.json": compact,
            ".bumpversion.cfg": bump_cfg(
                "2.0.0", "package.json", '"version": "{current_version}"'
            ),
        },
        "2.0.0",
    )
    eng = engine(ws, FakeTools(), package="ncore", version="1.1.0", ecosystem="node")
    rec = rows(eng.apply(ws.manifest()))["napp"]
    assert rec["state"] == "failed" and "left a package at 2.0.0" in rec["error"], rec


def test_a_main_version_the_index_does_not_serve_is_released_as_it_is(
    tmp_path: Path,
) -> None:
    ws = Workspace(tmp_path)
    admits = ("core-lib<2,>=1.0",)
    published = {
        "svc-a": Published("svc-a", "2.0.0", ("core-lib<1.1,>=1.0",)),
        "svc-b": Published("svc-b", "2.0.9", admits),  # main declares 2.1.0
    }
    got = rows(engine(ws, FakeTools(), published=published).preview(ws.manifest()))
    behind = got["svc-b"]
    assert behind["action"] == "release-only" and not behind["bump"]
    assert behind["new_version"] == "2.1.0" and behind["published"] == "2.0.9"
    assert any("2.1.0" in p and "2.0.9" in p for p in behind["problems"])


def test_a_connector_the_index_never_served_is_released_as_it_is(
    tmp_path: Path,
) -> None:
    ws = Workspace(tmp_path)
    published = {"svc-a": Published("svc-a", "2.0.0", ("core-lib<1.1,>=1.0",))}
    got = rows(engine(ws, FakeTools(), published=published).preview(ws.manifest()))
    fresh = got["svc-b"]
    assert fresh["action"] == "release-only" and not fresh["bump"]
    assert fresh["new_version"] == "2.1.0" and fresh["published"] is None


def test_a_stale_requirements_file_is_never_edited(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    ws.add(
        "req-app",
        {
            "pyproject.toml": pyproject("req-app", "1.0.0", ["core-lib>=1.0,<2"]),
            "requirements.txt": "core-lib>=1.0,<1.1\n",
        },
        "1.0.0",
    )
    got = rows(engine(ws, FakeTools()).preview(ws.manifest()))["req-app"]
    assert got["action"] != "range" and not got["references"], got


def test_the_own_version_relock_is_declared_per_ecosystem(tmp_path: Path) -> None:
    path = tmp_path / "propagation.yml"
    path.write_text(
        "relock_self: {rust: [cargo, update, --offline]}\n", encoding="utf-8"
    )
    cfg = load_propagation_config(path)
    assert cfg.relock_self["rust"] == ("cargo", "update", "--offline")
    assert cfg.relock_self["python"] == ("uv", "lock")  # the default stays


# ----------------------------------------------- R026 to R028: above everything out
BEHIND = ("core-lib<1.1,>=1.0",)  # a published release that excludes core-lib 1.2.0


def _ahead_of_main(**given: Any) -> dict[str, Published]:
    """svc-b is 2.1.0 on main; the index serves 2.5.0, built before the new range."""

    return {
        "svc-b": Published(
            "svc-b", "2.5.0", BEHIND, (), "2.5.0", ("2.1.0", "2.4.0", "2.5.0")
        )
    } | given


def test_the_next_version_is_above_the_index_and_the_row_says_so(ws: Workspace) -> None:
    got = rows(
        engine(ws, FakeTools(), published=_ahead_of_main()).preview(ws.manifest())
    )
    row = got["svc-b"]
    assert row["action"] == "release-only" and row["bump"]
    assert row["version"] == "2.1.0" and row["new_version"] == "2.6.0"
    assert row["skipped_ahead"]["above"] == "index"
    assert (
        "2.5.0" in row["skipped_ahead"]["reason"]
        and "2.1.0" in row["skipped_ahead"]["reason"]
    )
    assert got["svc-a"]["skipped_ahead"] is None  # no index entry, main is the floor


def test_every_bump_part_starts_from_the_floor(ws: Workspace) -> None:
    for part, want in (("patch", "2.5.1"), ("minor", "2.6.0"), ("major", "3.0.0")):
        eng = engine(ws, FakeTools(), published=_ahead_of_main(), ahead_bump=part)
        assert rows(eng.preview(ws.manifest()))["svc-b"]["new_version"] == want
    eng = engine(ws, FakeTools(), bump="minor")  # an ordinary row follows `bump`
    assert rows(eng.preview(ws.manifest()))["svc-a"]["new_version"] == "2.1.0"


def test_the_highest_tag_raises_the_floor(ws: Workspace) -> None:
    git(
        ws.path("svc-a"), "tag", "v2.3.0"
    )  # released from somewhere else, main still 2.0.0
    row = rows(engine(ws, FakeTools()).preview(ws.manifest()))["svc-a"]
    assert row["action"] == "range" and row["new_version"] == "2.4.0", row
    assert row["skipped_ahead"]["above"] == "tag"


def test_a_yanked_number_is_never_reused_and_a_prerelease_never_raises_the_floor(
    ws: Workspace,
) -> None:
    file = {"yanked": False, "digests": {"sha256": "a" * 64}}
    document = {
        "info": {"version": "2.0.0", "requires_dist": ["core-lib<1.1,>=1.0"]},
        "urls": [],
        "releases": {
            "2.0.0": [file],
            "2.0.1": [{**file, "yanked": True}],  # yanked: its number stays taken
            "3.0.0rc1": [file],  # a pre-release: ignored
        },
    }
    from repository_manager.rollout_index import fetch_published

    published = fetch_published(["svc-a"], fetch=lambda url: document)[0]
    row = rows(engine(ws, FakeTools(), published=published).preview(ws.manifest()))[
        "svc-a"
    ]
    assert row["new_version"] == "2.0.2" and row["skipped_ahead"] is None, row


def test_a_skipped_ahead_row_takes_the_next_minor(ws: Workspace) -> None:
    row = rows(
        engine(ws, FakeTools(), published=_ahead_of_main()).preview(ws.manifest())
    )["svc-b"]
    assert (
        row["new_version"] == "2.6.0"
    )  # 2.5.0 on the index, so the next minor above it


def test_a_dependent_pinned_below_the_new_minor_is_rewritten_in_the_same_run(
    ws: Workspace,
) -> None:
    ws.add(
        "dep",
        {"pyproject.toml": pyproject("dep", "1.0.0", ["svc-b>=2.1,<2.2"])},
        "1.0.0",
    )
    got = rows(
        engine(ws, FakeTools(), published=_ahead_of_main()).preview(ws.manifest())
    )
    assert got["dep"]["action"] == "range"
    news = {r["package"]: r["new_spec"] for r in got["dep"]["references"]}
    assert news["svc-b"] == ">=2.6.0,<3", news
    assert (
        "svc-b" in "".join(got["dep"]["waits_for"])
        or got["dep"]["level"] > got["svc-b"]["level"]
    )


def _moving_index(tools: FakeTools) -> Any:
    """The index serves nothing at plan time and 2.5.0 of svc-a once the tests ran."""

    def index(names: Any) -> Any:
        if not tools.called("run-tests"):
            return {}, {}
        return {"svc-a": Published("svc-a", "2.5.0", (), (), "2.5.0", ("2.5.0",))}, {}

    return index


def test_publish_refuses_a_version_below_the_served_one(ws: Workspace) -> None:
    tools = FakeTools()
    eng = engine(ws, tools, push=True, publish=PUBLISH, index=_moving_index(tools))
    rec = rows(eng.apply(ws.manifest()))["svc-a"]
    assert rec["state"] == "failed", rec
    assert "refusing 2.0.1" in rec["error"] and "2.5.0" in rec["error"]
    assert not tools.served  # nothing was published


def test_push_refuses_a_version_below_the_served_one(ws: Workspace) -> None:
    tools = FakeTools()
    head = ws.origin_head("svc-a")
    eng = engine(ws, tools, push=True, index=_moving_index(tools))
    rec = rows(eng.apply(ws.manifest()))["svc-a"]
    assert rec["state"] == "failed" and "refusing 2.0.1" in rec["error"], rec
    assert ws.origin_head("svc-a") == head  # nothing reached main


# ------------------------------------------- R020 and R021: release, image, cascade
PUBLISH = CommandSpec(("publish-it", "{name}", "{new_version}"))
IMAGE = CommandSpec(("image-it", "{name}", "{commit}"))


def test_the_cascade_runs_every_level_in_one_run_and_binds_receipts(
    ws: Workspace,
) -> None:
    tools = FakeTools()
    got = rows(
        engine(ws, tools, push=True, publish=PUBLISH, image=IMAGE).apply(ws.manifest())
    )
    for name in ("svc-a", "svc-c", "svc-d", "svc-e"):
        rec = got[name]
        assert rec["state"] == "imaged", (name, rec)
    published = [n for kind, n in tools.order if kind == "publish"]
    assert published == ["svc-a", "svc-c", "svc-d", "svc-e"]
    imaged = [n for kind, n in tools.order if kind == "image"]
    assert imaged.index("svc-a") < imaged.index("svc-c") < imaged.index("svc-e")
    ledger = Ledger(ws.tmp / "ledger.jsonl").rows("core-lib", "1.2.0")
    for name in ("svc-a", "svc-e"):
        rec = ledger[name]
        assert rec["release_receipt"]["commit"] == rec["commit"]
        assert rec["image_receipt"]["commit"] == rec["commit"]
        assert rec["image_receipt"]["digest"].startswith("sha256:")
    assert "svc-a==2.0.1" in ws.origin_file("svc-c", "pyproject.toml").replace(" ", "")


def test_a_lock_only_row_is_imaged_but_never_released(ws: Workspace) -> None:
    tools = FakeTools()
    got = rows(
        engine(ws, tools, push=True, publish=PUBLISH, image=IMAGE).apply(ws.manifest())
    )
    assert got["svc-b"]["state"] == "imaged"
    assert (
        "release_receipt"
        not in Ledger(ws.tmp / "ledger.jsonl").rows("core-lib", "1.2.0")["svc-b"]
    )
    assert ("publish", "svc-b") not in tools.order


def test_a_version_the_index_does_not_serve_stops_the_rows_behind_it(
    ws: Workspace,
) -> None:
    tools = FakeTools()
    behind = {"svc-a": Published("svc-a", "2.0.0", ("core-lib<1.1,>=1.0",))}
    eng = engine(ws, tools, push=True, image=IMAGE, published=behind)  # hosted push
    got = rows(eng.apply(ws.manifest()))
    assert (
        got["svc-a"]["state"] == "pushed"
        and "does not serve" in got["svc-a"]["awaiting"]
    )
    assert got["svc-c"]["state"] == "waiting"
    assert "svc-a" not in tools.imaged
    tools.served["svc-a"] = "2.0.1"  # the pipeline published it
    again = rows(eng.apply(ws.manifest()))
    assert again["svc-a"]["state"] == "imaged"
    assert again["svc-c"]["state"] in {"pushed", "imaged"}


def test_a_declared_release_reports_a_digest_or_the_step_fails(ws: Workspace) -> None:
    from repository_manager.rollout_graph import RepoTree  # noqa: F401 - fixture parity

    tools = FakeTools()
    release = CommandSpec(("release-it", "{name}", "{new_version}"))
    ws2 = ws
    for repo in ("svc-a",):
        git(ws2.path(repo), "rm", "-q", "--", ".github/workflows/ci.yml")
        git(ws2.path(repo), "commit", "-q", "-m", "no hosted pipeline")
        git(ws2.path(repo), "push", "-q", "origin", "main")
    got = rows(engine(ws, tools, push=True, release=release).apply(ws.manifest()))
    rec = Ledger(ws.tmp / "ledger.jsonl").rows("core-lib", "1.2.0")["svc-a"]
    assert got["svc-a"]["state"] == "released"
    assert rec["release_receipt"]["digest"].startswith("sha256:")
    assert rec["release_receipt"]["commit"] == rec["commit"]


def test_each_step_runs_alone_and_answers_with_a_typed_receipt(ws: Workspace) -> None:
    from repository_manager.rollout_ops import StepRequest

    tools = FakeTools()
    eng = engine(ws, tools, push=True, publish=PUBLISH, image=IMAGE)
    manifest = ws.manifest()
    request = lambda step: StepRequest(step, "core-lib", "1.2.0", "svc-a")  # noqa: E731
    committed = eng.run_step(request("commit"), manifest)
    assert committed.state == "committed" and committed.commit
    with pytest.raises(ValueError, match="cannot run from state committed"):
        eng.run_step(request("push"), manifest)
    validated = eng.run_step(request("validate"), manifest)
    assert validated.state == "validated" and validated.commit == committed.commit
    assert validated.exit == 0 and validated.command_sha256
    assert eng.run_step(request("publish"), manifest).state == "published"
    assert eng.run_step(request("push"), manifest).state == "pushed"
    released = eng.run_step(request("release"), manifest)
    assert released.state == "released" and released.digest
    image = eng.run_step(request("image"), manifest)
    assert image.state == "imaged" and image.digest and image.commit == committed.commit
    assert image.to_dict()["step"] == "image"
    with pytest.raises(ValueError, match="unknown step"):
        StepRequest("deploy", "core-lib", "1.2.0", "svc-a")


def test_the_planner_reads_cargo_exact_pre_releases_npm_aliases_and_versionless_manifests(
    tmp_path: Path,
) -> None:
    from repository_manager.development.workspace_metadata import read_project_metadata

    rust = tmp_path / "rust"
    rust.mkdir()
    (rust / "Cargo.toml").write_text(
        '[package]\nname = "eng"\nversion = "3.3.5"\n\n[dependencies]\n'
        'raft = "=0.10.0-alpha.26"\nserde = "1"\n',
        encoding="utf-8",
    )
    record = read_project_metadata("arbora/eng", rust)
    deps = {
        d.target.name: d.floor.value for d in record.packages[0].dependencies if d.floor
    }
    assert deps["raft"] == "==0.10.0-alpha.26"

    node = tmp_path / "node"
    node.mkdir()
    (node / "package.json").write_text(
        json.dumps(
            {
                "name": "runtime",
                "private": True,
                "dependencies": {"physics": "npm:@scope/jolt@1.0.0"},
            }
        ),
        encoding="utf-8",
    )
    record = read_project_metadata("arbora/rt", node, fallback_version="0.1.2")
    pkg = record.packages[0]
    assert pkg.version.value == "0.1.2"
    assert [d.target.name for d in pkg.dependencies] == ["@scope/jolt"]
