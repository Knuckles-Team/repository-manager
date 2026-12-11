"""The cargo-gate placement invariant, proved through real pytest collections.

The two merge-queue cargo-gate tests must run only where the cargo-gate CI
job selects them (``-m cargo_gate``). Every other selection — the unit suite's
addopts, the fast-tests pre-push hook's ``-m "not browser"`` — must collect
without them, because their fixture needs a compiler that really compiles and
a reflink-capable directory.
"""

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

CARGO_TESTS = (
    "tests/test_merge_queue.py::test_a_rust_repo_lands_through_the_queue_with_a_cargo_gate",
    "tests/test_merge_queue.py::test_the_cargo_gate_is_differential_not_absolute",
)


def _collect(markexpr: str) -> str:
    """One real collection of the merge-queue file under ``markexpr``; its node ids."""
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/test_merge_queue.py",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            "-m",
            markexpr,
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


def test_the_fast_tests_selection_collects_without_the_cargo_gate_tests() -> None:
    collected = _collect("not browser")
    for node in CARGO_TESTS:
        assert node not in collected, f"{node} must not be collected outside the cargo-gate job"


def test_the_dedicated_job_selection_keeps_the_cargo_gate_tests() -> None:
    collected = _collect("cargo_gate")
    for node in CARGO_TESTS:
        assert node in collected, f"{node} must be collected by the dedicated job's selection"
