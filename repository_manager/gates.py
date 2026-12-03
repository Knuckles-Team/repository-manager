"""The single implementation of "run this repo's declared pre-commit hooks".

**The blocking gap this module closes (GOC-60/P0.4).** The two-tier gate model
(GOC-59) declares hooks FAST (``pre-commit`` stage: formatters/linters, no
network/tests/compilers) or HEAVY (``pre-push`` stage: pytest, cargo, ``uv lock
--check``, ...). Before this module existed, ``--hook-stage pre-push`` appeared
**nowhere** in this codebase: ``Git._gate_before_push`` — despite its name — ran
ordinary commit-stage hooks (pre-commit's own default when ``--hook-stage`` is
omitted), so a repo's declared HEAVY hooks were never exercised by anything.
The two-tier model was undrivable through the tool meant to drive it.

**Collapses two duplicate "run pre-commit, parse the result" implementations**
that used to disagree on this exact point:

* ``repository_manager.scanner`` (deleted) — a two-pass prototype used by
  ``Git.validate_single_project`` (→ ``rm_projects action=validate``) and,
  separately, by ``Git._gate_before_push``. Neither call ever passed
  ``--hook-stage``.
* This module, now the ONLY place that shells out to ``pre-commit run`` to
  *check* (not stage/commit) a repo's hooks. Both callers above, and the new
  ``rm_gates`` MCP tool, call :func:`run_gate_stage` here.

``Git.pre_commit``/``Git.pre_commit_projects`` (the interactive stage-and-commit
helper backing the CLI's ``--pre-commit`` flag and the commit-prep step of
``rm_projects validate``'s auto-bump/auto-push chain) is deliberately left as
its own implementation: it stages (``git add -A``), retries once if a
formatter reformatted files, and returns a ``GitResult`` through
``Git.git_action`` — a mutating, retrying workflow with a different contract
than "run the hooks and report what happened", not another copy of it. It now
passes ``--hook-stage pre-commit`` explicitly (previously relied on
pre-commit's own default), so the tier it runs is declared, not implied.

``merge_queue``'s gate runner is also left alone: its ``GateSpec``/
``QueueConfig`` model runs arbitrary declared commands and diffs their output
against a baseline run on the base ref (a *differential landing decision*, not
"does this repo's own hook suite pass right now"). Genuinely different
semantics — see ``merge_queue.py``'s module docstring.

**Two more things this module now does, both in service of the same fast
release loop (see :mod:`repository_manager.gate_ledger`'s module docstring
for the incident that forced them).** First, :func:`run_gate_stage` records
every run it makes into the durable :class:`repository_manager.gate_ledger
.GateLedger` (unless a caller opts out with ``record=False``) -- a job store
that dies with the process cannot answer "what failed last time?", and that
question is what turned one repository's push into six hours of re-running a
90-minute wave for a handful of steps that had actually failed. Second, a
HEAVY-tier run against a Cargo-based repo takes a ``"build"`` reservation
from :mod:`repository_manager.task_queue` before shelling out to
``pre-commit`` -- ``cargo``'s shared ``CARGO_TARGET_DIR`` corrupts concurrent
writers (phantom ``E0599``), the exact incident that class exists to
prevent, and two heavy gates racing on the same repo's Cargo build is exactly
that shape. A refused reservation is reported back as ``deferred=True``, not
as a failure: the gate never ran, so there is nothing to have found.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import socket
import subprocess  # nosec B404 - fixed argv only, never shell=True
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from repository_manager import build_queue, gate_ledger, merge_queue, task_queue
from repository_manager import portable_fs as pfs
from repository_manager.execution.process_supervisor import ProcessSupervisor
from repository_manager.scan_models import HookResult, RepoScanResult

logger = logging.getLogger(__name__)

GateStage = Literal["fast", "heavy", "manual"]

#: Maps the tool-facing tier name to pre-commit's own ``--hook-stage`` value.
#: This dict IS the two-tier contract at the execution layer -- the one place
#: "fast" and "heavy" become the pre-commit stages that make it real.
HOOK_STAGE_BY_GATE_STAGE: dict[str, str] = {
    "fast": "pre-commit",
    "heavy": "pre-push",
    "manual": "manual",
}

_HOOK_LINE = re.compile(r"^(.+?)\.{5,}(Passed|Failed|Skipped)\s*$")
_DURATION_LINE = re.compile(r"^-\s*duration:\s*([\d.]+)\s*s?\s*$", re.IGNORECASE)

# Per-tier wall-clock ceilings. The FAST tier is diff-scoped lint/format work and
# genuinely should finish in minutes. The HEAVY tier runs a repo's full pytest /
# cargo / lockfile suite, which for the larger repos (scion-sdk,
# medulla) legitimately exceeds ten minutes -- a 600s ceiling there is not
# a safety net, it is a guaranteed timeout that reports as a gate FAILURE and so
# is indistinguishable from the gate actually finding a defect.
_DEFAULT_TIMEOUT_BY_STAGE = {"fast": 600, "heavy": 5400, "manual": 600}
_TIMEOUT_ENV_VAR = "RM_GATE_TIMEOUT_SECONDS"
_MAX_WORKERS_ENV_VAR = "RM_GATE_MAX_WORKERS"
_HEAVY_GATE_MAX_WORKERS = 2

# These libraries all size themselves independently from the host CPU count.
# A CPU quota only throttles the work after they have spawned it; it does not
# stop one pre-push hook from creating a pytest process pool, a Cargo compile
# pool, and a native-math thread pool at the same time.  Keep the policy at the
# one pre-commit subprocess chokepoint so CLI, MCP, and merge-queue
# push callers cannot drift.
_WORKER_LIMIT_ENV_VARS = (
    "PYTEST_XDIST_AUTO_NUM_WORKERS",
    "CARGO_BUILD_JOBS",
    "RUST_TEST_THREADS",
    "RAYON_NUM_THREADS",
    "TOKIO_WORKER_THREADS",
)
_SERIAL_NATIVE_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OMP_THREAD_LIMIT",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "GOTO_NUM_THREADS",
)


class GateResourceConfigurationError(ValueError):
    """A gate resource limit is malformed and execution must fail closed."""


def _positive_bounded_value(
    env: Mapping[str, str], name: str, *, default: int, maximum: int
) -> int:
    """Return a positive configured value without exceeding ``maximum``."""

    raw_value = env.get(name, str(default)).strip()
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise GateResourceConfigurationError(
            f"{name} must be a positive integer, got {raw_value!r}"
        ) from exc
    if value <= 0:
        raise GateResourceConfigurationError(
            f"{name} must be a positive integer, got {raw_value!r}"
        )
    return min(value, maximum)


def _apply_heavy_gate_limits(env: dict[str, str]) -> None:
    """Apply process and native-thread budgets to one heavy gate environment."""

    max_workers = _positive_bounded_value(
        env,
        _MAX_WORKERS_ENV_VAR,
        default=_HEAVY_GATE_MAX_WORKERS,
        maximum=_HEAVY_GATE_MAX_WORKERS,
    )
    env[_MAX_WORKERS_ENV_VAR] = str(max_workers)
    for name in _WORKER_LIMIT_ENV_VARS:
        env[name] = str(
            _positive_bounded_value(env, name, default=max_workers, maximum=max_workers)
        )
    for name in _SERIAL_NATIVE_THREAD_ENV_VARS:
        env[name] = str(_positive_bounded_value(env, name, default=1, maximum=1))
    # Hugging Face tokenizers expects a boolean rather than a thread count.
    env["TOKENIZERS_PARALLELISM"] = "false"


def precommit_gate_environment(
    hook_stage: str,
    source: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return a stage-aware, fail-closed pre-commit environment.

    Heavy/pre-push hooks may start pytest, Cargo, Tokio, Rayon, and native-math
    pools in one wave.  Their inherited settings are validated and capped;
    explicitly stricter positive settings survive.  Fast hooks receive none of
    those unrelated runtime variables.
    """

    env = dict(os.environ if source is None else source)
    if hook_stage == "pre-push":
        _apply_heavy_gate_limits(env)
    env["SKIP"] = (
        f"{env['SKIP']},no-commit-to-branch" if "SKIP" in env else "no-commit-to-branch"
    )
    return env


_GATE_PROCESS_SUPERVISOR = ProcessSupervisor()


def _run_gate_subprocess(
    argv: list[str], repo_path: str, env: Mapping[str, str], timeout: int
) -> subprocess.CompletedProcess[str]:
    """Run a gate in its own process group and clean up the group on timeout."""

    process = cast(
        subprocess.Popen[bytes],
        _GATE_PROCESS_SUPERVISOR.spawn(argv, cwd=Path(repo_path), env=env),
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        cleanup = _GATE_PROCESS_SUPERVISOR.terminate(process)
        if not cleanup.cleanup_ok:
            logger.error("Gate process-group cleanup incomplete: %s", cleanup.error)
        raise
    return subprocess.CompletedProcess(
        args=argv,
        returncode=cast(int, process.returncode),
        stdout=stdout.decode(errors="replace"),
        stderr=stderr.decode(errors="replace"),
    )


def default_gate_timeout(stage: str) -> int:
    """Wall-clock ceiling for ``stage``, overridable via ``RM_GATE_TIMEOUT_SECONDS``.

    An explicit override applies to every tier; otherwise the per-tier default
    applies. A non-numeric or non-positive override is ignored rather than
    crashing a push.
    """
    raw = os.environ.get(_TIMEOUT_ENV_VAR)
    if raw:
        try:
            override = int(raw)
        except ValueError:
            override = 0
        if override > 0:
            return override
    return _DEFAULT_TIMEOUT_BY_STAGE.get(stage, 600)


def _run_pre_commit(
    repo_path: str,
    hook_stage: str,
    *,
    files: list[str] | None = None,
    hook_ids: list[str] | None = None,
    timeout: int = 600,
) -> subprocess.CompletedProcess:
    """The one ``pre-commit run --hook-stage <stage>`` invocation in this codebase.

    ``files`` (non-empty) scopes per-file hooks to just those paths via
    ``--files`` instead of ``--all-files`` -- much faster on large repos;
    ``always_run`` hooks still run regardless, so nothing is skipped, only
    narrowed. ``hook_ids`` (non-empty) additionally restricts the run to those
    specific hook ids (used by ``profile`` when a caller wants to time one
    named hook in isolation).
    """
    env = precommit_gate_environment(hook_stage)

    scope = ["--files", *files] if files else ["--all-files"]
    argv = [
        *pfs.pre_commit_launcher(env),
        "run",
        *(hook_ids or []),
        "--hook-stage",
        hook_stage,
        *scope,
        "--verbose",
    ]

    return _run_gate_subprocess(argv, repo_path, env, timeout)


#: A hook whose EXECUTABLE is absent did not find a defect -- it never ran.
#: pre-commit surfaces that as an ordinary ``Failed``, so without this the two
#: are indistinguishable to every caller.
#:
#: Measured 2026-08-21: the repository-manager MCP pod ships git and python but
#: no Rust toolchain, so all SIX of medulla's cargo/maturin pre-push
#: hooks "failed" in 46 seconds and the push was refused with
#: "Pre-push gate failed (<six hook names>); push aborted. Fix the gate." That
#: reads exactly like a quality verdict. It cost two full investigation cycles
#: before anyone checked whether `cargo` existed in that container -- and the
#: gate could never have passed there regardless of the code.
_UNRUNNABLE_MARKERS = (
    "executable not found",
    "not found in $path",
    "command not found",
    # The Python-level shape (`FileNotFoundError: [Errno 2] No such file or
    # directory: 'node'`) -- deliberately keeping the trailing `: '` so a hook
    # that merely could not open a DATA file ("cat: foo.json: No such file or
    # directory") is not miscredited to a missing toolchain.
    "no such file or directory: '",
    "is not installed",
)


def _is_unrunnable(body: str) -> bool:
    """Did this hook fail because its TOOL is missing, not because the code is?"""
    lowered = body.lower()
    if "executable `" in lowered and "` not found" in lowered:
        return True
    return any(marker in lowered for marker in _UNRUNNABLE_MARKERS)


def parse_gate_output(output: str) -> list[HookResult]:
    """Parse ``pre-commit run --verbose`` output into timed :class:`HookResult`s.

    ``--verbose`` prints, per hook::

        Hook Name................................................Passed
        - hook id: hook-id
        - duration: 1.01s

        <hook stdout/stderr, if any>

    The duration line is parsed here so every caller of :func:`run_gate_stage`
    gets real per-hook timings for free from the same run that already checked
    pass/fail -- no second invocation needed for ``profile``.
    """
    lines = output.split("\n")
    hooks: list[HookResult] = []

    current_hook_name: str | None = None
    current_status: str | None = None
    current_duration: float | None = None
    current_output: list[str] = []

    def _save() -> None:
        if not current_hook_name:
            return
        body = "\n".join(current_output).strip() if current_status == "Failed" else ""
        hooks.append(
            HookResult(
                hook_id=current_hook_name.strip(),
                passed=current_status in ("Passed", "Skipped"),
                output=body,
                duration_s=current_duration,
                unrunnable=bool(body) and _is_unrunnable(body),
            )
        )

    for line in lines:
        stripped = line.strip()
        match = _HOOK_LINE.match(stripped)
        if match:
            _save()
            current_hook_name = match.group(1).strip().rstrip(".")
            current_status = match.group(2)
            current_duration = None
            current_output = []
            continue
        duration_match = _DURATION_LINE.match(stripped)
        if duration_match and current_hook_name:
            current_duration = float(duration_match.group(1))
            continue
        if current_hook_name:
            current_output.append(line)

    _save()
    return hooks


#: The one file whose presence at a repo's root means "a HEAVY-tier run here
#: might invoke `cargo`" -- the same signal
#: :data:`repository_manager.task_queue.EXECUTION_CLASSES`'s ``"build"``
#: class exists to arbitrate (a shared ``CARGO_TARGET_DIR`` corrupts
#: concurrent writers with phantom ``E0599``).
_CARGO_MANIFEST = "Cargo.toml"


def _failing_test_ids(hook: HookResult) -> list[str]:
    """Test ids *hook*'s own captured output reports failed/errored.

    Reuses :func:`repository_manager.merge_queue._pytest_ids` -- the parser
    already proven against pytest's stable ``-rfE`` short-summary contract --
    rather than writing a second one that could quietly drift from it. A hook
    that isn't pytest at all simply yields no ids, which is correct: nothing
    here claims pytest's output contract holds for a hook that never
    promised it.
    """
    return sorted(merge_queue._pytest_ids(hook.output))


def _gate_ledger_metadata(repo_path: str) -> dict[str, Any]:
    """Best-effort environment facts folded into a gate-ledger row.

    Every fact gathered here can fail for a reason that has nothing to do
    with the gate that just ran (no git repo, no ``.mergequeue.yaml``, no
    discoverable ``.venv``, ...), and a ledger row missing one field is still
    a useful row -- so each is independently best-effort and degrades to its
    safe default rather than aborting the whole record. This function never
    raises.
    """
    repo_id = ""
    try:
        repo_id = build_queue.stable_repository_id(repo_path)
    except Exception:  # noqa: BLE001 - metadata gathering must never break a gate verdict
        logger.warning(
            "gate-ledger metadata: could not resolve a stable repo id for %r; "
            "recording the row without one rather than failing the gate",
            repo_path,
            exc_info=True,
        )

    git_sha = ""
    try:
        sha_proc = subprocess.run(  # nosec B603 B607
            ["git", "-C", repo_path, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if sha_proc.returncode == 0:
            git_sha = sha_proc.stdout.strip()
    except Exception:  # noqa: BLE001 - metadata gathering must never break a gate verdict
        logger.warning(
            "gate-ledger metadata: could not resolve git HEAD for %r; "
            "recording the row without a git_sha rather than failing the gate",
            repo_path,
            exc_info=True,
        )

    tree_dirty = False
    try:
        status_proc = subprocess.run(  # nosec B603 B607
            ["git", "-C", repo_path, "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if status_proc.returncode == 0:
            tree_dirty = bool(status_proc.stdout.strip())
    except Exception:  # noqa: BLE001 - metadata gathering must never break a gate verdict
        logger.warning(
            "gate-ledger metadata: could not resolve git tree-dirty status for "
            "%r; recording the row with tree_dirty=False rather than failing "
            "the gate",
            repo_path,
            exc_info=True,
        )

    toolchain_fingerprint = ""
    try:
        config = merge_queue.load_config(repo_path)
        toolchain_fingerprint = merge_queue._environment_signature(
            Path(repo_path), config
        )
    except Exception:  # noqa: BLE001 - no .mergequeue.yaml degrades, never raises
        logger.warning(
            "gate-ledger metadata: could not compute a toolchain fingerprint "
            "for %r (no .mergequeue.yaml or similar); recording the row "
            "without one rather than failing the gate",
            repo_path,
            exc_info=True,
        )

    return {
        "repo_id": repo_id,
        "git_sha": git_sha,
        "tree_dirty": tree_dirty,
        "toolchain_fingerprint": toolchain_fingerprint,
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
    }


def _write_full_gate_log(repo_path: str, stage: str, raw_output: str) -> str:
    """RM-GOVERNANCE-R014: persist the complete hook-run output; return its path.

    Only called for a run that completed, so a log on disk is never the
    record of an interrupted run. Best-effort: an unwritable log directory
    yields ``""`` and never changes the verdict.
    """
    root = Path(
        os.environ.get("REPOSITORY_MANAGER_GATE_LOG_DIR")
        or (pfs.state_home() / "repository-manager" / "gate-logs")
    )
    name = f"{Path(repo_path).name}-{stage}-{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}.log"
    try:
        root.mkdir(parents=True, exist_ok=True)
        target = root / name
        target.write_text(raw_output, encoding="utf-8")
    except OSError:
        return ""
    return str(target)


def _record_gate_run(
    hooks: list[HookResult],
    *,
    repo_path: str,
    stage: str,
    scope: str,
    trigger: str,
    hook_ids_requested: list[str] | None,
    success: bool,
    exit_code: int,
    duration_s: float,
    error: str | None,
) -> str:
    """Map one gate invocation into :meth:`GateLedger.record_run` and write it.

    ``outcome`` is ``"passed"`` when the hook passed, else ``"failed"`` --
    the only two verdicts a pre-commit run itself produces here; ``unrunnable``
    carries through verbatim so a missing toolchain never masquerades as a
    real failure inside the ledger either. Every FAILING hook gets a
    ``failing_tests`` entry even when no test ids were extracted from it
    (an empty list, not a missing key) -- that is what drives the ledger's
    clear-on-improve behaviour for hooks that are not pytest at all, or that
    failed before pytest printed a single ``FAILED``/``ERROR`` line.

    Metadata gathering (:func:`_gate_ledger_metadata`) is already fully
    best-effort. What is NOT swallowed here is a ``ValueError`` from
    :meth:`GateLedger.record_run` itself -- that means THIS function handed
    it a malformed observation (a contract bug in the mapping above, not a
    storage outage), and hiding it would make record_run's own validation
    guard decorative. Every other exception -- a ledger that cannot even be
    constructed, a write that cannot land -- is a lost observation, and
    turning that into a failed gate would be worse than having no ledger.
    """
    metadata = _gate_ledger_metadata(repo_path)
    hooks_payload = [
        {
            "hook_id": h.hook_id,
            "outcome": "passed" if h.passed else "failed",
            "unrunnable": h.unrunnable,
            "duration_s": h.duration_s,
            "output_tail": h.output,
        }
        for h in hooks
    ]
    failing_tests = {h.hook_id: _failing_test_ids(h) for h in hooks if not h.passed}
    try:
        return gate_ledger.default_gate_ledger().record_run(
            repo_id=metadata["repo_id"],
            repo_path=repo_path,
            stage=stage,
            scope=scope,
            trigger=trigger,
            success=success,
            exit_code=exit_code,
            duration_s=duration_s,
            hooks=hooks_payload,
            failing_tests=failing_tests,
            hook_ids_requested=hook_ids_requested,
            git_sha=metadata["git_sha"],
            tree_dirty=metadata["tree_dirty"],
            toolchain_fingerprint=metadata["toolchain_fingerprint"],
            hostname=metadata["hostname"],
            pid=metadata["pid"],
            error=error or "",
        )
    except ValueError:
        raise
    except Exception:  # noqa: BLE001 - a ledger outage is not a gate verdict
        return ""


@dataclass
class _GateInvocation:
    """Everything :func:`_run_gate_process` needs to shell out to pre-commit.

    Bundled so the helper stays under the 7-parameter cap -- these fields are
    exactly the subset of :func:`run_gate_stage`'s own parameters (plus the
    two values it derives before the subprocess call) that the process-running
    step needs; nothing here changes behaviour versus passing them loose.
    """

    repo_path: str
    stage: str
    hook_stage: str
    files: list[str] | None
    hook_ids: list[str] | None
    effective_timeout: int
    needs_build_reservation: bool


def _missing_hook_output_error(
    raw_output: str, hook_stage: str, returncode: int
) -> str:
    """Diagnostic text for a non-zero exit that parsed no failing hook lines.

    This is the env/install/config-error case (no hook ever ran) rather than
    an ordinary hook failure -- the real diagnostic lives only in the raw
    pre-commit output, so surface its tail rather than leaving ``error`` empty.
    """
    tail = "\n".join(raw_output.strip().splitlines()[-40:]).strip()
    if tail:
        return (
            f"pre-commit --hook-stage {hook_stage} exited {returncode} "
            f"with no parseable hook results (likely an init/config/environment "
            f"error):\n{tail}"
        )
    return f"pre-commit --hook-stage {hook_stage} exited {returncode} with no output."


def _needs_build_reservation(
    stage: str, colocated: bool | None, repo_path: str
) -> bool:
    """Does this HEAVY run need the shared ``"build"`` reservation first?

    True only for a HEAVY-tier, explicitly-colocated run against a repo with
    a ``Cargo.toml`` at its root -- see :func:`run_gate_stage`'s docstring
    ("Build reservation") for why each of those three conditions matters.
    """
    if stage != "heavy" or colocated is not True:
        return False
    return os.path.exists(os.path.join(repo_path, _CARGO_MANIFEST))


def _gate_execution_exception_result(
    invocation: _GateInvocation, started: float, exc: Exception
) -> RepoScanResult:
    """Map execution/configuration exceptions without growing runner complexity."""

    error = (
        f"Invalid gate resource configuration: {exc}"
        if isinstance(exc, GateResourceConfigurationError)
        else (
            f"Error executing the {invocation.stage!r} "
            f"({invocation.hook_stage}) gate: {type(exc).__name__}"
        )
    )
    return RepoScanResult(
        repo_path=invocation.repo_path,
        success=False,
        exit_code=-1,
        error=error,
        stage=invocation.stage,
        duration_s=time.monotonic() - started,
    )


def _host_lease_unavailable() -> type[Exception]:
    from repository_manager.governance import lanes

    return lanes.LeaseUnavailable


@contextlib.contextmanager
def _heavy_gate_host_lease(invocation: _GateInvocation) -> Iterator[Any]:
    """RM-GOVERNANCE-R023.6: hold one leased inventory-host slot for a heavy gate.

    Active only for the heavy stage, and only once an inventory file is
    configured (``REPOSITORY_MANAGER_HOST_INVENTORY_FILE``); otherwise the gate
    runs as before. The lease is released in ``finally``.
    """
    from repository_manager.governance import lanes

    if invocation.stage != "heavy" or not os.environ.get(lanes.HOST_INVENTORY_FILE_ENV):
        yield None
        return
    with lanes.hold_host_lease(
        lanes.HEAVY_GATE_RESOURCE,
        operation=f"gate:{invocation.stage}",
        lane=Path(invocation.repo_path).name,
    ) as lease:
        yield lease


def _run_reserved_pre_commit(
    invocation: _GateInvocation,
) -> subprocess.CompletedProcess:
    """Run pre-commit, inside a ``build`` reservation when the stage needs one."""
    if invocation.needs_build_reservation:
        with task_queue.acquire(
            "build",
            operation=f"gate:{invocation.stage}",
            path=invocation.repo_path,
            colocated=True,
        ):
            return _run_pre_commit(
                invocation.repo_path,
                invocation.hook_stage,
                files=invocation.files,
                hook_ids=invocation.hook_ids,
                timeout=invocation.effective_timeout,
            )
    return _run_pre_commit(
        invocation.repo_path,
        invocation.hook_stage,
        files=invocation.files,
        hook_ids=invocation.hook_ids,
        timeout=invocation.effective_timeout,
    )


def _run_gate_process(
    invocation: _GateInvocation, started: float
) -> tuple[subprocess.CompletedProcess | None, RepoScanResult | None]:
    """Run pre-commit for *invocation*, taking a build reservation if needed.

    Returns ``(process, None)`` on a completed run, or ``(None, result)`` with
    the early-return :class:`RepoScanResult` to hand back verbatim when the
    build reservation was refused, the run timed out, or it raised -- each of
    those is a DEFERRAL or a non-verdict, never an ordinary hook failure, so
    the mapping to a result lives here exactly as it did inline before.
    """
    try:
        with _heavy_gate_host_lease(invocation):
            result = _run_reserved_pre_commit(invocation)
    except _host_lease_unavailable() as exc:
        return None, RepoScanResult(
            repo_path=invocation.repo_path,
            success=False,
            exit_code=-1,
            deferred=True,
            error=(
                f"DEFERRED, not a verdict: no inventory host has a free slot for "
                f"the HEAVY gate of {invocation.repo_path}: {exc}. The gate did "
                f"not run; retry once a host slot frees."
            ),
            stage=invocation.stage,
            duration_s=time.monotonic() - started,
        )
    except task_queue.TaskQueueError as exc:
        # The build reservation was refused (every POOL slot busy, or -- were
        # this call ever made without colocated=True -- ColocationRequired).
        # This is a DEFERRAL, not a verdict: the gate never ran, so there is
        # nothing here to have found a defect. Reporting it as an ordinary
        # failure is how transient build contention turns into a false
        # regression on whatever code happened to be checked out at the time.
        return None, RepoScanResult(
            repo_path=invocation.repo_path,
            success=False,
            exit_code=-1,
            deferred=True,
            error=(
                f"DEFERRED, not a verdict: the HEAVY gate for {invocation.repo_path} "
                f"needs a 'build' reservation (a Cargo.toml is present) and none "
                f"was free: {exc}. The gate did not run against this code; retry "
                f"once a build slot frees rather than treating this as a hook "
                f"failure."
            ),
            stage=invocation.stage,
            duration_s=time.monotonic() - started,
        )
    except subprocess.TimeoutExpired:
        return None, RepoScanResult(
            repo_path=invocation.repo_path,
            success=False,
            exit_code=-1,
            error=(
                f"TIMEOUT after {invocation.effective_timeout}s running the "
                f"{invocation.stage!r} ({invocation.hook_stage}) gate -- the gate "
                f"did NOT finish, so this is not a hook verdict. Raise "
                f"{_TIMEOUT_ENV_VAR} or speed up the suite; do not read this as "
                f"the gate finding a defect."
            ),
            stage=invocation.stage,
            duration_s=time.monotonic() - started,
        )
    except Exception as e:
        return None, _gate_execution_exception_result(invocation, started, e)
    return result, None


def run_gate_stage(
    repo_path: str,
    stage: GateStage,
    *,
    files: list[str] | None = None,
    hook_ids: list[str] | None = None,
    timeout: int | None = None,
    trigger: str = "run",
    scope: str = "full_wave",
    colocated: bool | None = None,
    record: bool = True,
) -> RepoScanResult:
    """Run one repo's declared hooks at one tier and report the result.

    This is the single execution primitive behind the ``rm_gates`` MCP tool,
    ``rm_projects action=validate`` (via ``Git.validate_single_project``), the
    pre-push gate ``Git.push_project`` runs automatically before every push
    (via ``Git._gate_before_push``). ``stage="fast"`` passes ``--hook-stage
    pre-commit``; ``stage="heavy"`` passes ``--hook-stage pre-push``;
    ``stage="manual"`` runs explicitly selected release hooks only.

    ``hook_ids`` (non-empty) narrows the run to those specific declared hook
    ids instead of every hook at ``stage`` -- e.g. the phase-transition
    barrier scopes to just ``["dependency-readiness"]`` so a retry loop reruns
    one fast network-bound check, not a repo's entire heavy suite (pytest,
    mypy, ...) on every poll. A repo whose ``.pre-commit-config.yaml`` does
    not declare a requested hook id reports as a failure with no parseable
    hooks (pre-commit's own "No hook with ID" error surfaces via ``error``) --
    never silently treated as "nothing to check".

    Returns a :class:`RepoScanResult` whose ``hooks`` carry per-hook pass/fail
    AND timing (``HookResult.duration_s``), and whose top-level ``duration_s``
    is the measured wall-clock time of the whole invocation.

    ``trigger``/``scope`` are recorded facts, not behaviour switches -- they
    answer "why did this run happen" (``"run"``/``"validate"``/``"pre-push"``,
    ...) and "how much of the suite did it cover" (``"full_wave"`` the
    default, or a caller-defined narrower scope such as a retest) for the
    gate ledger (see below); they do not change what pre-commit is asked to
    do. ``colocated`` and ``record`` gate two independent pieces of new
    behaviour:

    * **Build reservation.** When ``stage="heavy"`` and the repo has a
      ``Cargo.toml`` at its root, this function is about to invoke
      ``pre-commit``'s pre-push hooks, which may run ``cargo build`` --
      contending for the same shared ``CARGO_TARGET_DIR`` corruption hazard
      :data:`repository_manager.task_queue.EXECUTION_CLASSES`'s ``"build"``
      class exists to arbitrate. ``colocated=True`` takes that reservation
      (via :func:`repository_manager.task_queue.acquire`) before running the
      gate and releases it after; a refused reservation is reported back as
      ``RepoScanResult(success=False, deferred=True, ...)`` -- the gate did
      NOT run, so this is a deferral to retry, never a verdict about the
      code. ``colocated`` left at its default (``None``/not ``True``) skips
      the reservation entirely rather than erroring, exactly like
      :func:`task_queue.acquire`'s own PARTITION-policy exemption -- a repo
      with no Rust toolchain has nothing to contend over, and a caller with
      no proof of same-node execution should not be forced to reason about a
      resource it cannot safely arbitrate.
    * **Ledger recording.** With ``record=True`` (the default), the finished
      run -- every hook's outcome, any pytest ids it reported failing, and
      the toolchain/commit metadata the run happened under -- is written to
      :func:`repository_manager.gate_ledger.default_gate_ledger` so a later
      caller can ask "what failed last time?" without re-running the whole
      wave (see that module's docstring for the incident this closes). The
      returned :class:`RepoScanResult`'s ``run_id`` carries the ledger's
      identifier for that write, or ``""`` when ``record=False`` or the
      write could not complete. Recording is best-effort end to end: a
      ledger outage never changes ``success``/``exit_code``/``hooks`` below.
    """
    if stage not in HOOK_STAGE_BY_GATE_STAGE:
        raise ValueError(
            f"unknown gate stage {stage!r}; expected fast, heavy, or manual"
        )

    if not os.path.exists(os.path.join(repo_path, ".pre-commit-config.yaml")):
        return RepoScanResult(
            repo_path=repo_path,
            success=True,
            exit_code=0,
            hooks=[],
            error="No .pre-commit-config.yaml found.",
            stage=stage,
        )

    hook_stage = HOOK_STAGE_BY_GATE_STAGE[stage]
    effective_timeout = timeout if timeout is not None else default_gate_timeout(stage)

    needs_build_reservation = _needs_build_reservation(stage, colocated, repo_path)

    started = time.monotonic()
    process, early_result = _run_gate_process(
        _GateInvocation(
            repo_path=repo_path,
            stage=stage,
            hook_stage=hook_stage,
            files=files,
            hook_ids=hook_ids,
            effective_timeout=effective_timeout,
            needs_build_reservation=needs_build_reservation,
        ),
        started,
    )
    if early_result is not None:
        return early_result
    assert process is not None  # guaranteed when early_result is None
    result = process
    duration_s = time.monotonic() - started

    raw_output = result.stdout + "\n" + result.stderr
    hooks = parse_gate_output(raw_output)
    success = result.returncode == 0

    # When pre-commit exits non-zero but produced NO parseable failing hook
    # lines (env/install/config error before any hook ran), the real
    # diagnostic lives only in raw_output -- surface it as `error` so the
    # failure is never silently empty.
    error: str | None = None
    if not success and not any(not h.passed for h in hooks):
        error = _missing_hook_output_error(raw_output, hook_stage, result.returncode)

    run_id = ""
    if record:
        run_id = _record_gate_run(
            hooks,
            repo_path=repo_path,
            stage=stage,
            scope=scope,
            trigger=trigger,
            hook_ids_requested=hook_ids,
            success=success,
            exit_code=result.returncode,
            duration_s=duration_s,
            error=error,
        )

    return RepoScanResult(
        repo_path=repo_path,
        success=success,
        exit_code=result.returncode,
        hooks=hooks,
        raw_output=raw_output,
        error=error,
        stage=stage,
        duration_s=duration_s,
        run_id=run_id,
        log_path=_write_full_gate_log(repo_path, stage, raw_output),
    )


def _format_failed_hook(hook: HookResult, max_lines_per_hook: int) -> str:
    """Render one failing hook's trimmed output as an ``explain`` bullet."""
    body_lines = [ln for ln in hook.output.splitlines() if ln.strip()]
    snippet = "\n".join(body_lines[:max_lines_per_hook])
    if len(body_lines) > max_lines_per_hook:
        snippet += (
            f"\n... ({len(body_lines) - max_lines_per_hook} more line(s) truncated)"
        )
    if snippet:
        return f"- {hook.hook_id}:\n{snippet}"
    return f"- {hook.hook_id}: failed (no captured output)"


def explain_gate_result(result: RepoScanResult, *, max_lines_per_hook: int = 12) -> str:
    """Condense a :class:`RepoScanResult` to the actionable lines: what failed, why.

    Powers ``rm_gates action=explain`` -- a full ``raw_output`` dump is often
    thousands of lines (every passing hook's verbose header); this keeps only
    the failing hooks' own output, trimmed.
    """
    label = result.stage or "gate"
    if result.success:
        return f"{result.repo_path}: {label} passed ({len(result.hooks)} hook(s))."

    parts = [f"{result.repo_path}: {label} FAILED (exit {result.exit_code})"]
    failed = [h for h in result.hooks if not h.passed]
    if not failed and result.error:
        parts.append(result.error)
    parts.extend(_format_failed_hook(h, max_lines_per_hook) for h in failed)
    return "\n".join(parts)


def profile_gate_result(result: RepoScanResult) -> list[dict[str, Any]]:
    """Per-hook timings for one gate run, slowest first.

    Powers ``rm_gates action=profile``: without measured per-hook numbers the
    FAST tier silently rots back into a slow tier, and there is no way to see
    which hook to trim.
    """
    return [
        {
            "hook_id": h.hook_id,
            "duration_s": h.duration_s,
            "passed": h.passed,
        }
        for h in sorted(result.hooks, key=lambda h: h.duration_s or 0.0, reverse=True)
    ]
