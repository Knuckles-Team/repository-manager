"""Tests for the single gate-execution engine (repository_manager.gates).

Covers what the old ``repository_manager.scanner`` prototype tested (parsing,
"no parseable hook results" surfacing) PLUS the thing that module could never
prove: that ``stage="heavy"`` actually reaches ``--hook-stage pre-push`` and
therefore fires a hook declared ONLY at that stage, while ``stage="fast"``
does not.
"""

import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from repository_manager import gates
from tests.conftest import isolated_git_subprocess_env

PY = Path(
    sys.executable
).as_posix()  # portable interpreter token (no python3 on Windows)


def _completed(returncode: int, stdout: str = "", stderr: str = ""):
    return subprocess.CompletedProcess(
        args=[
            "pre-commit",
            "run",
            "--hook-stage",
            "pre-commit",
            "--all-files",
            "--verbose",
        ],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


def test_init_failure_surfaces_raw_output(tmp_path):
    """A non-zero pre-commit with no parseable hooks must report the real error."""
    (tmp_path / ".pre-commit-config.yaml").write_text("repos: []\n")
    boom = "An error has occurred: InvalidConfigError\nfailed to install hook env"

    with mock.patch.object(
        gates, "_run_pre_commit", return_value=_completed(1, stderr=boom)
    ):
        result = gates.run_gate_stage(str(tmp_path), "fast")

    assert result.success is False
    assert result.exit_code == 1
    assert result.hooks == []
    assert result.error is not None
    assert "InvalidConfigError" in result.error
    assert result.stage == "fast"


def test_real_hook_failure_not_overridden(tmp_path):
    """When a hook genuinely fails, error stays None and the hook is captured."""
    (tmp_path / ".pre-commit-config.yaml").write_text("repos: []\n")
    output = (
        "ruff.....................................................................Failed\n"
        "- hook id: ruff\n"
        "- duration: 0.42s\n\n"
        "E501 line too long\n"
    )

    with mock.patch.object(
        gates, "_run_pre_commit", return_value=_completed(1, stdout=output)
    ):
        result = gates.run_gate_stage(str(tmp_path), "fast")

    assert result.success is False
    failed = [h for h in result.hooks if not h.passed]
    assert len(failed) == 1
    assert failed[0].hook_id == "ruff"
    assert failed[0].duration_s == 0.42
    assert result.error is None


def test_success_passes_cleanly(tmp_path):
    (tmp_path / ".pre-commit-config.yaml").write_text("repos: []\n")
    output = "ruff.....................................................................Passed\n- hook id: ruff\n- duration: 0.1s\n"

    with mock.patch.object(
        gates, "_run_pre_commit", return_value=_completed(0, stdout=output)
    ):
        result = gates.run_gate_stage(str(tmp_path), "fast")

    assert result.success is True
    assert result.error is None
    assert result.hooks[0].duration_s == 0.1


def test_no_config_is_a_clean_skip(tmp_path):
    result = gates.run_gate_stage(str(tmp_path), "fast")
    assert result.success is True
    assert result.hooks == []
    assert "No .pre-commit-config.yaml" in (result.error or "")


def test_unknown_stage_rejected(tmp_path):
    (tmp_path / ".pre-commit-config.yaml").write_text("repos: []\n")
    try:
        gates.run_gate_stage(str(tmp_path), "medium")  # type: ignore[arg-type]
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "fast" in str(e) and "heavy" in str(e)


def test_run_pre_commit_passes_the_hook_stage_flag(tmp_path):
    """The literal fix: --hook-stage must reach the subprocess argv."""
    with mock.patch.object(
        gates, "_run_gate_subprocess", return_value=_completed(0)
    ) as run:
        gates._run_pre_commit(str(tmp_path), "pre-push", files=["a.py"])
    argv = run.call_args.args[0]
    assert "--hook-stage" in argv
    assert argv[argv.index("--hook-stage") + 1] == "pre-push"
    assert "--files" in argv and "a.py" in argv


def test_run_pre_commit_caps_inherited_resource_fanout_at_two(tmp_path):
    """A host's four-worker/Tokio defaults cannot escape into a heavy gate."""
    hostile = {
        "PYTEST_XDIST_AUTO_NUM_WORKERS": "4",
        "CARGO_BUILD_JOBS": "96",
        "RUST_TEST_THREADS": "96",
        "RAYON_NUM_THREADS": "96",
        "TOKIO_WORKER_THREADS": "96",
        "OMP_NUM_THREADS": "96",
        "OMP_THREAD_LIMIT": "96",
        "OPENBLAS_NUM_THREADS": "96",
        "MKL_NUM_THREADS": "96",
        "NUMEXPR_NUM_THREADS": "96",
        "BLIS_NUM_THREADS": "96",
        "VECLIB_MAXIMUM_THREADS": "96",
        "GOTO_NUM_THREADS": "96",
        "TOKENIZERS_PARALLELISM": "true",
        "SKIP": "operator-skip",
    }
    with mock.patch.dict(gates.os.environ, hostile, clear=True):
        with mock.patch.object(
            gates, "_run_gate_subprocess", return_value=_completed(0)
        ) as run:
            gates._run_pre_commit(str(tmp_path), "pre-push")

    env = run.call_args.args[2]
    assert env["RM_GATE_MAX_WORKERS"] == "2"
    for name in (
        "PYTEST_XDIST_AUTO_NUM_WORKERS",
        "CARGO_BUILD_JOBS",
        "RUST_TEST_THREADS",
        "RAYON_NUM_THREADS",
        "TOKIO_WORKER_THREADS",
    ):
        assert env[name] == "2"
    for name in (
        "OMP_NUM_THREADS",
        "OMP_THREAD_LIMIT",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "GOTO_NUM_THREADS",
    ):
        assert env[name] == "1"
    assert env["TOKENIZERS_PARALLELISM"] == "false"
    assert env["SKIP"] == "operator-skip,no-commit-to-branch"


def test_run_pre_commit_defaults_to_two_workers(tmp_path):
    with mock.patch.dict(gates.os.environ, {}, clear=True):
        with mock.patch.object(
            gates, "_run_gate_subprocess", return_value=_completed(0)
        ) as run:
            gates._run_pre_commit(str(tmp_path), "pre-push")

    env = run.call_args.args[2]
    assert env["RM_GATE_MAX_WORKERS"] == "2"
    assert env["PYTEST_XDIST_AUTO_NUM_WORKERS"] == "2"
    assert env["CARGO_BUILD_JOBS"] == "2"
    assert env["RUST_TEST_THREADS"] == "2"
    assert env["RAYON_NUM_THREADS"] == "2"
    assert env["TOKIO_WORKER_THREADS"] == "2"


def test_run_pre_commit_preserves_stricter_worker_limits(tmp_path):
    strict = {
        "RM_GATE_MAX_WORKERS": "1",
        "PYTEST_XDIST_AUTO_NUM_WORKERS": "1",
        "CARGO_BUILD_JOBS": "1",
        "RUST_TEST_THREADS": "1",
        "RAYON_NUM_THREADS": "1",
        "TOKIO_WORKER_THREADS": "1",
    }
    with mock.patch.dict(gates.os.environ, strict, clear=True):
        with mock.patch.object(
            gates, "_run_gate_subprocess", return_value=_completed(0)
        ) as run:
            gates._run_pre_commit(str(tmp_path), "pre-push")

    env = run.call_args.args[2]
    assert all(env[name] == "1" for name in strict)


def test_fast_gate_does_not_inject_heavy_runtime_limits(tmp_path):
    with mock.patch.dict(gates.os.environ, {}, clear=True):
        with mock.patch.object(
            gates, "_run_gate_subprocess", return_value=_completed(0)
        ) as run:
            gates._run_pre_commit(str(tmp_path), "pre-commit")

    env = run.call_args.args[2]
    assert "RM_GATE_MAX_WORKERS" not in env
    assert "PYTEST_XDIST_AUTO_NUM_WORKERS" not in env
    assert "TOKIO_WORKER_THREADS" not in env
    assert "OMP_NUM_THREADS" not in env


@pytest.mark.parametrize("invalid", ["", "many", "0", "-2"])
def test_run_pre_commit_refuses_invalid_worker_limit(tmp_path, invalid):
    with mock.patch.dict(
        gates.os.environ, {"RM_GATE_MAX_WORKERS": invalid}, clear=True
    ):
        with mock.patch.object(gates, "_run_gate_subprocess") as run:
            with pytest.raises(ValueError, match="RM_GATE_MAX_WORKERS"):
                gates._run_pre_commit(str(tmp_path), "pre-push")
    run.assert_not_called()


@pytest.mark.parametrize(
    ("name", "invalid"),
    [("TOKIO_WORKER_THREADS", "0"), ("OMP_NUM_THREADS", "many")],
)
def test_run_pre_commit_refuses_invalid_runtime_limit(tmp_path, name, invalid):
    with mock.patch.dict(gates.os.environ, {name: invalid}, clear=True):
        with mock.patch.object(gates, "_run_gate_subprocess") as run:
            with pytest.raises(ValueError, match=name):
                gates._run_pre_commit(str(tmp_path), "pre-push")
    run.assert_not_called()


def test_run_gate_subprocess_terminates_process_group_on_timeout(tmp_path):
    process = mock.MagicMock()
    process.communicate.side_effect = subprocess.TimeoutExpired(["pre-commit"], 10)
    supervisor = mock.MagicMock()
    supervisor.spawn.return_value = process
    supervisor.terminate.return_value.cleanup_ok = True

    with mock.patch.object(gates, "_GATE_PROCESS_SUPERVISOR", supervisor):
        with pytest.raises(subprocess.TimeoutExpired):
            gates._run_gate_subprocess(
                ["pre-commit", "run"], str(tmp_path), {}, timeout=10
            )

    supervisor.terminate.assert_called_once_with(process)


def test_explain_gate_result_condenses_to_failures(tmp_path):
    (tmp_path / ".pre-commit-config.yaml").write_text("repos: []\n")
    output = (
        "ruff.....................................................................Failed\n"
        "- hook id: ruff\n- duration: 0.2s\n\nE501 line too long at foo.py:12\n"
    )
    with mock.patch.object(
        gates, "_run_pre_commit", return_value=_completed(1, stdout=output)
    ):
        result = gates.run_gate_stage(str(tmp_path), "fast")

    explanation = gates.explain_gate_result(result)
    assert "FAILED" in explanation
    assert "ruff" in explanation
    assert "E501" in explanation


def test_profile_gate_result_sorts_slowest_first(tmp_path):
    (tmp_path / ".pre-commit-config.yaml").write_text("repos: []\n")
    output = (
        "fast-hook................................................................Passed\n"
        "- hook id: fast-hook\n- duration: 0.1s\n\n"
        "slow-hook................................................................Passed\n"
        "- hook id: slow-hook\n- duration: 3.5s\n\n"
    )
    with mock.patch.object(
        gates, "_run_pre_commit", return_value=_completed(0, stdout=output)
    ):
        result = gates.run_gate_stage(str(tmp_path), "fast")

    profile = gates.profile_gate_result(result)
    assert [p["hook_id"] for p in profile] == ["slow-hook", "fast-hook"]
    assert profile[0]["duration_s"] == 3.5


# ---------------------------------------------------------------------------
# Live proof: a hook declared ONLY at pre-push fires at stage="heavy" and not
# at stage="fast". No mocking of pre-commit itself -- this is the actual CLI.
# ---------------------------------------------------------------------------


def _init_repo_with_tiered_hooks(tmp_path):
    env = isolated_git_subprocess_env()
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True, env=env)  # nosec B603 B607
    subprocess.run(
        ["git", "config", "user.email", "a@b.c"], cwd=tmp_path, check=True, env=env
    )  # nosec B603 B607
    subprocess.run(
        ["git", "config", "user.name", "test"], cwd=tmp_path, check=True, env=env
    )  # nosec B603 B607
    (tmp_path / ".pre-commit-config.yaml").write_text(
        "default_stages: [pre-commit]\n"
        "repos:\n"
        "- repo: local\n"
        "  hooks:\n"
        "  - id: fast-only\n"
        "    name: fast-only\n"
        "    entry: " + PY + " -c \"print('FAST_ONLY_RAN')\"\n"
        "    language: system\n"
        "    always_run: true\n"
        "    pass_filenames: false\n"
        "  - id: heavy-only\n"
        "    name: heavy-only\n"
        "    entry: " + PY + " -c \"print('HEAVY_ONLY_RAN')\"\n"
        "    language: system\n"
        "    always_run: true\n"
        "    pass_filenames: false\n"
        "    stages: [pre-push, manual]\n"
    )
    (tmp_path / "file.txt").write_text("hello\n")
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True, env=env)  # nosec B603 B607
    subprocess.run(
        ["git", "commit", "-q", "-m", "init"], cwd=tmp_path, check=True, env=env
    )  # nosec B603 B607


def test_stage_fast_does_not_fire_the_pre_push_only_hook(tmp_path):
    _init_repo_with_tiered_hooks(tmp_path)
    result = gates.run_gate_stage(str(tmp_path), "fast")
    ran = {h.hook_id for h in result.hooks}
    assert "fast-only" in ran
    assert "heavy-only" not in ran
    assert "HEAVY_ONLY_RAN" not in result.raw_output


def test_stage_heavy_fires_the_pre_push_only_hook(tmp_path):
    """The actual proof requested: heavy reaches a hook fast never can."""
    _init_repo_with_tiered_hooks(tmp_path)
    result = gates.run_gate_stage(str(tmp_path), "heavy")
    ran = {h.hook_id for h in result.hooks}
    assert "heavy-only" in ran
    assert "HEAVY_ONLY_RAN" in result.raw_output
    # default_stages: [pre-commit] means the fast-tier hook does NOT re-run
    # at pre-push -- confirms stage scoping is exact, not additive/leaky.
    assert "fast-only" not in ran


def test_manual_stage_runs_only_explicit_release_hook(tmp_path):
    """Manual readiness remains runnable after routine pre-push excludes it."""
    _init_repo_with_tiered_hooks(tmp_path)
    result = gates.run_gate_stage(
        str(tmp_path), "manual", hook_ids=["heavy-only"], record=False
    )
    assert result.success
    assert {hook.hook_id for hook in result.hooks} == {"heavy-only"}
    assert "HEAVY_ONLY_RAN" in result.raw_output


# ---------------------------------------------------------------------------
# Live proof: `hook_ids` narrows a run to specific declared hooks, so a caller
# can run ONE fast network-bound hook instead of a repo's entire heavy suite
# (pytest, mypy, ...). No mocking of pre-commit itself.
# ---------------------------------------------------------------------------


def _init_repo_with_two_heavy_hooks(tmp_path):
    env = isolated_git_subprocess_env()
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True, env=env)  # nosec B603 B607
    subprocess.run(
        ["git", "config", "user.email", "a@b.c"], cwd=tmp_path, check=True, env=env
    )  # nosec B603 B607
    subprocess.run(
        ["git", "config", "user.name", "test"], cwd=tmp_path, check=True, env=env
    )  # nosec B603 B607
    (tmp_path / ".pre-commit-config.yaml").write_text(
        "default_stages: [pre-commit]\n"
        "repos:\n"
        "- repo: local\n"
        "  hooks:\n"
        "  - id: heavy-one\n"
        "    name: heavy-one\n"
        "    entry: " + PY + " -c \"print('HEAVY_ONE_RAN')\"\n"
        "    language: system\n"
        "    always_run: true\n"
        "    pass_filenames: false\n"
        "    stages: [pre-push, manual]\n"
        "  - id: heavy-two\n"
        "    name: heavy-two\n"
        "    entry: " + PY + " -c \"print('HEAVY_TWO_RAN')\"\n"
        "    language: system\n"
        "    always_run: true\n"
        "    pass_filenames: false\n"
        "    stages: [pre-push, manual]\n"
    )
    (tmp_path / "file.txt").write_text("hello\n")
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True, env=env)  # nosec B603 B607
    subprocess.run(
        ["git", "commit", "-q", "-m", "init"], cwd=tmp_path, check=True, env=env
    )  # nosec B603 B607


def test_hook_ids_scopes_to_just_that_hook(tmp_path):
    _init_repo_with_two_heavy_hooks(tmp_path)
    result = gates.run_gate_stage(str(tmp_path), "heavy", hook_ids=["heavy-one"])
    ran = {h.hook_id for h in result.hooks}
    assert ran == {"heavy-one"}
    assert "HEAVY_ONE_RAN" in result.raw_output
    assert "HEAVY_TWO_RAN" not in result.raw_output
    assert result.success is True


def test_hook_ids_reports_a_failure_for_an_undeclared_hook(tmp_path):
    """A repo that hasn't declared the requested hook id fails closed (never
    silently 'nothing to check') -- this is exactly the raw behavior
    `dependency_readiness.hook_declared` exists to detect ahead of time, so
    ``await_gate_readiness`` can report "not yet adopted" instead of this
    generic pre-commit error."""
    _init_repo_with_two_heavy_hooks(tmp_path)
    result = gates.run_gate_stage(
        str(tmp_path), "heavy", hook_ids=["dependency-readiness"]
    )
    assert result.success is False
    assert result.hooks == []
    assert result.error is not None


def test_one_red_check_refuses_admission_even_though_the_rest_are_green(tmp_path):
    """RM-GOVERNANCE-R019: a fix is accepted only when every declared quality
    gate passes TOGETHER, not individually. Five of the declared checks here
    stand in for the named ones (complexity/cccc, KISS, duplication/
    dupehound, clone-detection/jscpd, compiler lint/clippy) and all pass; the
    sixth (the test suite) fails. The combined run must still refuse as a
    whole, and every check's own verdict must still be visible -- a caller
    cannot act on "mostly green".
    """
    (tmp_path / ".pre-commit-config.yaml").write_text("repos: []\n")
    output = (
        "cccc.....................................................................Passed\n"
        "- hook id: cccc\n- duration: 0.10s\n\n"
        "kiss.....................................................................Passed\n"
        "- hook id: kiss\n- duration: 0.11s\n\n"
        "dupehound................................................................Passed\n"
        "- hook id: dupehound\n- duration: 0.12s\n\n"
        "jscpd.....................................................................Passed\n"
        "- hook id: jscpd\n- duration: 0.13s\n\n"
        "clippy...................................................................Passed\n"
        "- hook id: clippy\n- duration: 0.14s\n\n"
        "pytest...................................................................Failed\n"
        "- hook id: pytest\n- duration: 0.42s\n\n"
        "FAILED tests/test_thing.py::test_it - AssertionError\n"
    )

    with mock.patch.object(
        gates, "_run_pre_commit", return_value=_completed(1, stdout=output)
    ):
        result = gates.run_gate_stage(str(tmp_path), "fast")

    assert result.success is False
    by_id = {hook.hook_id: hook.passed for hook in result.hooks}
    assert by_id == {
        "cccc": True,
        "kiss": True,
        "dupehound": True,
        "jscpd": True,
        "clippy": True,
        "pytest": False,
    }


def test_all_declared_checks_passing_is_the_only_way_to_admit(tmp_path):
    """The positive side of the same contract: every one of the same six
    checks passing is what makes the combined run succeed."""
    (tmp_path / ".pre-commit-config.yaml").write_text("repos: []\n")
    output = "".join(
        f"{name}.....................................................................Passed\n"
        f"- hook id: {name}\n- duration: 0.10s\n\n"
        for name in ("cccc", "kiss", "dupehound", "jscpd", "clippy", "pytest")
    )

    with mock.patch.object(
        gates, "_run_pre_commit", return_value=_completed(0, stdout=output)
    ):
        result = gates.run_gate_stage(str(tmp_path), "fast")

    assert result.success is True
    assert all(hook.passed for hook in result.hooks)
    assert len(result.hooks) == 6


@pytest.mark.spec("RM-GOVERNANCE-R014")
def test_full_hook_output_is_captured_and_an_interrupted_run_is_not_a_pass(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("REPOSITORY_MANAGER_GATE_LOG_DIR", str(tmp_path / "logs"))
    (tmp_path / ".pre-commit-config.yaml").write_text("repos: []\n")
    long_body = "\n".join(f"line {i}" for i in range(5000))
    out = f"hook-a...............Passed\n{long_body}\n"
    with mock.patch.object(
        gates, "_run_pre_commit", return_value=_completed(0, stdout=out)
    ):
        done = gates.run_gate_stage(str(tmp_path), "fast", record=False)
    assert done.log_path
    assert Path(done.log_path).read_text(encoding="utf-8") == done.raw_output
    assert "line 4999" in Path(done.log_path).read_text(encoding="utf-8")

    with mock.patch.object(
        gates,
        "_run_pre_commit",
        side_effect=subprocess.TimeoutExpired(cmd="pre-commit", timeout=1),
    ):
        cut = gates.run_gate_stage(str(tmp_path), "fast", record=False)
    assert cut.success is False
    assert cut.log_path == ""
