"""Deterministic, resumable version propagation across the workspace (RM-RELEASE-R009).

One command moves a new version of one package through everything that depends
on it. The workspace graph, the transitive dependents and their levels come
from the existing planner (:mod:`repository_manager.rollout_graph`); the engine
here chooses nothing a plan did not: for each ready dependent it

1. **commits** in a fresh ``git worktree add`` off ``origin/<default>``: the
   range edit by the contract policy, the repository's declared preparation
   step, the relock, the bump through the repository's own tool, a changelog
   entry, spec status, hooks, and one commit with the repository's identity;
2. **validates** the commit by running the repository's own tests through the
   declared executor command, in parallel, one failing repository never
   blocking another;
3. **pushes** the validated commit to the default branch, only when asked.

There is no pull request and no hosted-CI wait. Every step appends a receipt
bound to the commit to an append-only ledger keyed by (package, version,
repository), so a re-run resumes where it stopped and never bumps twice. All
process calls go through the injectable :class:`Runner`, so tests use fakes.
"""

from __future__ import annotations

import concurrent.futures as cf
import configparser
import datetime as _dt
import hashlib
import json
import os
import re
import string
import subprocess
import threading
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from repository_manager.rollout_graph import (
    PlanRow,
    RepoTree,
    WorkspaceGraph,
    discover_trees,
    forge_slugs,
    plan_propagation,
    read_workspace_graph,
    scan_tree,
    sought_names,
)
from repository_manager.rollout_index import Published, fetch_published
from repository_manager.rollout_ops import (
    StepReceipt,
    StepRequest,
    digest_of,
    receipt_from,
)
from repository_manager.rollout_refs import (
    BumpPolicy,
    admits,
    drift_of,
    edit_reference,
    normalize,
    parse_version,
)

TRANSIENT = re.compile(
    r"(NOTES\.md|HANDOFF|BASELINE|\.log$|\.venv/|__pycache__|\.bak$|\.orig$|\.rej$)"
)
DEFAULT_JOBS = 6
PLACEHOLDERS = frozenset(
    {
        "repo",
        "name",
        "lane",
        "worktree",
        "package",
        "version",
        "candidate",
        "commit",
        "branch",
        "new_version",
        "digest",
    }
)
LOCK_FILES = {"python": "uv.lock", "rust": "Cargo.lock", "node": "package-lock.json"}
DEFAULT_RELOCK: dict[str, tuple[str, ...]] = {
    "python": ("uv", "lock", "--upgrade-package", "{package}", "--refresh"),
    "rust": ("cargo", "update", "--package", "{package}"),
    "node": ("npm", "install", "--package-lock-only", "--ignore-scripts"),
}
DEFAULT_RELOCK_SELF: dict[str, tuple[str, ...]] = {
    "python": ("uv", "lock"),
    "rust": ("cargo", "update", "--workspace"),
    "node": ("npm", "install", "--package-lock-only", "--ignore-scripts"),
}
REPORTED = (
    "state",
    "commit",
    "error",
    "receipt",
    "awaiting",
    "action",
    "new_version",
)
MAX_ROUNDS = 32
FAILED = {
    "failed",
    "validation_failed",
    "publish_failed",
    "release_failed",
    "image_failed",
    "stale",
}
PUSHED = {"pushed", "released", "imaged", "release_failed", "image_failed"}
ADOPTABLE = {
    "committed",
    "validated",
    "validation_failed",
    "published",
    "publish_failed",
}


# --------------------------------------------------------------------- process seam
@dataclass(frozen=True)
class Completed:
    returncode: int
    stdout: str = ""
    stderr: str = ""

    @property
    def output(self) -> str:
        return (self.stdout or "") + (self.stderr or "")


class Runner(Protocol):
    def __call__(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None = None,
        timeout: int | None = None,
    ) -> Completed: ...


def subprocess_runner(
    argv: Sequence[str], *, cwd: Path | None = None, timeout: int | None = None
) -> Completed:
    """Real runner: no shell, captured text output."""
    try:
        proc = subprocess.run(  # argv list, no shell
            list(argv),
            cwd=str(cwd) if cwd else None,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return Completed(127, "", f"{type(exc).__name__}: {exc}")
    return Completed(proc.returncode, proc.stdout, proc.stderr)


# ------------------------------------------------------------------- version helpers
def locked_version(lock_text: str, dependency: str) -> str | None:
    try:
        data = tomllib.loads(lock_text)
    except tomllib.TOMLDecodeError:
        return None
    for pkg in data.get("package", []) or []:
        if normalize(str(pkg.get("name", ""))) == normalize(dependency):
            return str(pkg.get("version"))
    return None


def docker_pins(repo: Path, current: str, new: str, package: str | None) -> None:
    """Move ``<package>==<current>`` pins in Dockerfiles to ``new``."""

    if not package:
        return
    pin = re.compile(
        rf"({re.escape(package)}(?:\[[^\]]*\])?==){re.escape(current)}\b",
        re.IGNORECASE,
    )
    for docker in sorted(
        {*repo.glob("Dockerfile*"), *repo.glob("docker/*Dockerfile*")}
    ):
        text = docker.read_text(encoding="utf-8")
        new_text = pin.sub(rf"\g<1>{new}", text)
        if new_text != text:
            docker.write_text(new_text, encoding="utf-8")


def _pyproject_version_edit(
    repo: Path, current: str, new: str
) -> list[tuple[str, str, str]]:
    """A Cargo or npm repository has no ``pyproject.toml`` version line to move."""

    if not (repo / "pyproject.toml").is_file():
        return []
    return [("pyproject.toml", f'version = "{current}"', f'version = "{new}"')]


def bump_files(repo: Path, current: str, new: str, package: str | None) -> list[str]:
    """Patch-bump per the repository's bumpversion config plus Dockerfile pins.

    Returns warnings. ``pyproject.toml`` is always bumped.
    """
    warnings: list[str] = []
    edits = _pyproject_version_edit(repo, current, new)
    for cfg_name in (".bumpversion.cfg", "setup.cfg"):
        cfg_path = repo / cfg_name
        if not cfg_path.is_file():
            continue
        cp = configparser.RawConfigParser()
        cp.read(cfg_path, encoding="utf-8")
        if not cp.has_section("bumpversion"):
            continue
        for sec in cp.sections():
            m = re.match(r"bumpversion:file(?:\([^)]*\))?:(.*)$", sec)
            if not m:
                continue
            search = cp.get(sec, "search", fallback="{current_version}")
            replace = cp.get(sec, "replace", fallback="{new_version}")
            edits.append(
                (
                    m.group(1).strip(),
                    search.replace("{current_version}", current),
                    replace.replace("{new_version}", new),
                )
            )
        edits.append(
            (cfg_name, f"current_version = {current}", f"current_version = {new}")
        )
    bmv = (_pyproject(repo).get("tool") or {}).get("bumpversion") or {}
    for entry in bmv.get("files", []) or []:
        fname = entry.get("filename")
        if fname:
            edits.append(
                (
                    fname,
                    str(entry.get("search", "{current_version}")).replace(
                        "{current_version}", current
                    ),
                    str(entry.get("replace", "{new_version}")).replace(
                        "{new_version}", new
                    ),
                )
            )
    if bmv:
        edits.append(
            (
                "pyproject.toml",
                f'current_version = "{current}"',
                f'current_version = "{new}"',
            )
        )
    seen: set[tuple[str, str]] = set()
    for rel, search, replace in edits:
        if (rel, search) in seen:
            continue
        seen.add((rel, search))
        path = repo / rel
        if not path.is_file():
            warnings.append(f"bumpversion file missing: {rel}")
            continue
        text = path.read_text(encoding="utf-8")
        if search not in text:
            if rel != "pyproject.toml" or "current_version" not in search:
                warnings.append(f"bumpversion search not found in {rel}")
            continue
        path.write_text(text.replace(search, replace), encoding="utf-8")
    docker_pins(repo, current, new, package)
    return warnings


def add_changelog_entry(repo: Path, version: str, line: str, today: str) -> None:
    path = repo / "CHANGELOG.md"
    entry = f"## [{version}] - {today}\n\n### Changed\n- {line}\n\n"
    if not path.is_file():
        path.write_text(f"# Changelog\n\n{entry}", encoding="utf-8")
        return
    text = path.read_text(encoding="utf-8")
    if f"## [{version}]" in text:
        return
    m = re.search(r"^## \[(?!Unreleased)", text, re.M)
    if m:
        text = text[: m.start()] + entry + text[m.start() :]
    else:
        text = text.rstrip("\n") + "\n\n" + entry
    path.write_text(text, encoding="utf-8")


# ----------------------------------------------------------------------------- ledger
def default_ledger_path() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(
            os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state"
        )
    return base / "repository-manager" / "rollout" / "ledger.jsonl"


class Ledger:
    """Append-only JSONL; the latest record per (package, version, repo) wins."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else default_ledger_path()
        self._lock = threading.Lock()

    def rows(self, package: str, version: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        if not self.path.is_file():
            return out
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("package") == package and rec.get("version") == version:
                out[rec["repo"]] = {**out.get(rec["repo"], {}), **rec}
        return out

    def record(self, row: dict[str, Any]) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------- config
@dataclass(frozen=True)
class CommandSpec:
    """A declared command: an argv template, a timeout and an optional reviewed digest."""

    argv: tuple[str, ...]
    timeout: int = 3600
    file: str | None = None
    sha256: str | None = None

    def render(self, **values: str) -> list[str]:
        return [part.format_map(_Strict(values)) for part in self.argv]

    def verify_reviewed(self) -> None:
        """Refuse a command whose reviewed file changed since it was reviewed."""

        if not self.sha256:
            return
        digest = hashlib.sha256(Path(str(self.file)).read_bytes()).hexdigest()
        if digest != self.sha256:
            raise ValueError(f"{self.file} no longer matches its reviewed sha256")


class _Strict(dict[str, str]):
    def __missing__(self, key: str) -> str:
        raise ValueError(f"placeholder {{{key}}} has no value here")


@dataclass(frozen=True)
class PropagationConfig:
    """Operator configuration: the commands that are not ours to name."""

    executor: CommandSpec | None = None
    prepare: CommandSpec | None = None
    publish: CommandSpec | None = None
    release: CommandSpec | None = None
    image: CommandSpec | None = None
    relock: Mapping[str, tuple[str, ...]] = field(
        default_factory=lambda: dict(DEFAULT_RELOCK)
    )
    relock_self: Mapping[str, tuple[str, ...]] = field(
        default_factory=lambda: dict(DEFAULT_RELOCK_SELF)
    )
    jobs: int = DEFAULT_JOBS


def default_config_path() -> Path:
    from repository_manager.workspace_manifest import default_runtime_manifest_path

    return default_runtime_manifest_path().parent / "propagation.yml"


def _command(raw: Any, label: str) -> CommandSpec:
    if not isinstance(raw, dict) or not isinstance(raw.get("command"), list):
        raise ValueError(f"{label} must be a mapping with a command list")
    unknown = set(raw) - {"command", "timeout", "file", "sha256"}
    if unknown:
        raise ValueError(f"{label}: unknown keys {sorted(unknown)}")
    argv = tuple(str(part) for part in raw["command"])
    for part in argv:
        for _, field_name, _, _ in string.Formatter().parse(part):
            if field_name and field_name not in PLACEHOLDERS:
                raise ValueError(f"{label}: unknown placeholder {{{field_name}}}")
    if not argv:
        raise ValueError(f"{label}: empty command")
    return CommandSpec(
        argv, int(raw.get("timeout", 3600)), raw.get("file"), raw.get("sha256")
    )


def load_propagation_config(path: Path | None = None) -> PropagationConfig:
    """Read ``propagation.yml``; absent means no executor and no preparation step."""

    import yaml

    target = Path(path) if path else default_config_path()
    if not target.is_file():
        return PropagationConfig()
    data = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    unknown = set(data) - {
        "executor",
        "prepare",
        "publish",
        "release",
        "image",
        "relock",
        "relock_self",
        "jobs",
    }
    if unknown:
        raise ValueError(f"{target}: unknown keys {sorted(unknown)}")
    declared = {
        key: _command(data[key], key) if key in data else None
        for key in ("executor", "prepare", "publish", "release", "image")
    }
    return PropagationConfig(
        relock=_relock_map(data, "relock", DEFAULT_RELOCK),
        relock_self=_relock_map(data, "relock_self", DEFAULT_RELOCK_SELF),
        jobs=int(data.get("jobs", DEFAULT_JOBS)),
        **declared,
    )


def _relock_map(
    data: Mapping[str, Any], key: str, default: Mapping[str, tuple[str, ...]]
) -> dict[str, tuple[str, ...]]:
    """The defaults per ecosystem, replaced where ``propagation.yml`` declares a command."""

    given = {
        str(eco): tuple(str(p) for p in argv)
        for eco, argv in (data.get(key) or {}).items()
    }
    return {**default, **given}


def _planned_state(row: PlanRow) -> str:
    if row.action == "unaffected":
        return "unaffected"
    return "planned" if row.ready else "waiting"


def _with_package(argv: Sequence[str], package: str) -> list[str]:
    return [part.format(package=package) for part in argv]


def _releases(rec: dict[str, Any]) -> bool:
    """A row that changed source has a new version to release; a relock does not."""

    return rec.get("action") in {"range", "release-only"} and bool(
        rec.get("new_version")
    )


# ---------------------------------------------------------------------------- engine
def _planned_version(row: PlanRow) -> str:
    if not row.new_version:
        raise RuntimeError("the plan carries no new version for this row")
    return row.new_version


@dataclass
class RolloutConfig:
    package: str
    version: str
    ecosystem: str = "python"
    raise_floor: bool = False
    bump: str = "patch"
    ahead_bump: str = "minor"
    only: tuple[str, ...] = ()
    jobs: int = DEFAULT_JOBS
    push: bool = False
    source: str = "origin"
    fetch: bool = False
    candidate: str = ""
    spec: str = "none (dependency rollout)"
    trailers: tuple[str, ...] = ()
    workspace_root: Path = field(default_factory=lambda: Path.cwd())
    worktree_root: Path = field(
        default_factory=lambda: (
            Path.home() / ".local" / "state" / "repository-worktrees"
        )
    )

    @property
    def branch(self) -> str:
        return f"propagate/{normalize(self.package)}-{self.version}"


def bump_version(
    run: Runner, wt: Path, current: str, new: str, package: str | None
) -> list[str]:
    """The one bump step (the only place that knows how a repository versions itself).

    A repository that still carries a bumpversion configuration is bumped from
    that configuration; every other repository goes through the shared
    ``pipelines-connector version`` command, where the version lives in
    ``pyproject.toml`` alone. Switching the remainder is a change to this
    function only.
    """

    if _has_bumpversion_config(wt):
        return bump_files(wt, current, new, package)
    res = run(["pipelines-connector", "version", "--root", str(wt), "set", new], cwd=wt)
    if res.returncode:
        raise RuntimeError("pipelines-connector version failed: " + res.output[-400:])
    docker_pins(wt, current, new, package)
    return []


def _has_bumpversion_config(wt: Path) -> bool:
    if (wt / ".bumpversion.cfg").is_file():
        return True
    setup = wt / "setup.cfg"
    if setup.is_file():
        cp = configparser.RawConfigParser()
        cp.read(setup, encoding="utf-8")
        if cp.has_section("bumpversion"):
            return True
    return bool((_pyproject(wt).get("tool") or {}).get("bumpversion"))


def _pyproject(repo: Path) -> dict[str, Any]:
    path = repo / "pyproject.toml"
    return tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def archived_identifiers(
    manifest: Mapping[str, Any], run: Runner
) -> tuple[set[str], dict[str, str]]:
    """Manifest identifiers the forge reports archived, and the owners it could not ask."""

    slugs = forge_slugs(manifest)
    archived: set[str] = set()
    errors: dict[str, str] = {}
    for owner in sorted({o for o, _ in slugs.values()}):
        res = run(
            [
                "gh",
                "repo",
                "list",
                owner,
                "--archived",
                "-L",
                "2000",
                "--json",
                "name",
                "-q",
                ".[].name",
            ]
        )
        if res.returncode:
            errors[owner] = "archived flag unavailable: " + res.output.strip()[-200:]
            continue
        names = set(res.stdout.split())
        archived |= {i for i, (o, n) in slugs.items() if o == owner and n in names}
    return archived, errors


class Rollout:
    def __init__(
        self,
        config: RolloutConfig,
        *,
        runner: Runner = subprocess_runner,
        ledger: Ledger | None = None,
        today: Callable[[], str] | None = None,
        settings: PropagationConfig | None = None,
        index: Callable[
            [Sequence[str]], tuple[dict[str, Published], dict[str, str]]
        ] = fetch_published,
    ) -> None:
        self._wire(settings, index)
        self.cfg = config
        self.run = runner
        self.ledger = ledger or Ledger()
        self.today = today or (lambda: _dt.date.today().isoformat())
        self._precommit_lock = threading.Lock()

    def _wire(
        self,
        settings: PropagationConfig | None,
        index: Callable[[Sequence[str]], tuple[dict[str, Published], dict[str, str]]],
    ) -> None:
        self.settings = settings or PropagationConfig()
        self.index = index
        self.index_errors: dict[str, str] = {}
        self.archived_errors: dict[str, str] = {}

    # ------------------------------------------------------------------- plan
    def read_workspace(
        self, manifest: dict[str, Any]
    ) -> tuple[WorkspaceGraph, list[str]]:
        archived, self.archived_errors = archived_identifiers(manifest, self.run)
        trees, missing = discover_trees(
            manifest, self.cfg.workspace_root, self.cfg.source, archived
        )
        return read_workspace_graph(trees), missing

    def plan(self, manifest: dict[str, Any]) -> tuple[list[PlanRow], WorkspaceGraph]:
        wg, _ = self.read_workspace(manifest)
        published, self.index_errors = self.index(
            [n for eco, n in wg.owners if eco == "python"]
        )
        rows = plan_propagation(
            wg,
            self.cfg.package,
            self.cfg.version,
            ecosystem=self.cfg.ecosystem,
            raise_floor=self.cfg.raise_floor,
            only=self.cfg.only,
            local_publish=self.settings.publish is not None,
            published=published,
            completed=self._completed(),
            policy=BumpPolicy(self.cfg.bump, self.cfg.ahead_bump),
        )
        return rows, wg

    def _completed(self) -> dict[str, str]:
        """Repositories whose new version the index is confirmed to serve."""

        rows = self.ledger.rows(self.cfg.package, self.cfg.version)
        return {
            r["identifier"]: r["new_version"]
            for r in rows.values()
            if r.get("state") in {"released", "imaged"} and r.get("new_version")
        }

    def preview(self, manifest: dict[str, Any]) -> dict[str, Any]:
        """The plan, annotated with the ledger. Writes nothing (``fetch`` only moves refs)."""

        if self.cfg.fetch:
            self.fetch(list(self.read_workspace(manifest)[0].trees.values()))
        rows, wg = self.plan(manifest)
        prior = self.ledger.rows(self.cfg.package, self.cfg.version)
        out = []
        for row in rows:
            item = row.to_dict()
            item["state"] = prior.get(item["name"], {}).get("state", "planned")
            out.append(item)
        return {
            "rows": out,
            "unreadable": wg.unreadable,
            "index_errors": {**self.index_errors, **self.archived_errors},
        }

    # ------------------------------------------------------------------ apply
    def fetch(self, trees: Sequence[RepoTree]) -> None:
        def one(tree: RepoTree) -> None:
            self.run(
                ["git", "fetch", "-q", "origin", tree.default_branch()],
                cwd=tree.path,
                timeout=600,
            )

        with cf.ThreadPoolExecutor(max_workers=max(1, self.cfg.jobs)) as ex:
            list(ex.map(one, trees))

    def apply(self, manifest: dict[str, Any]) -> dict[str, Any]:
        """Commit, validate and (with ``push``) push, release and image every ready dependent.

        With ``push`` a released level lets the next one start in the same run:
        the plan is read again once the releases are confirmed, until a round
        changes no row. A version the index does not serve yet ends the run
        for the rows behind it; the next run continues from the ledger.
        """

        rows, wg = self._fetched_plan(manifest)
        failed: set[str] = set()  # a failure is reported, not retried in this run
        for _ in range(MAX_ROUNDS):
            before = self._states()
            self._round(rows, wg, failed)
            failed |= self._failed()
            if not self.cfg.push or self._states() == before:
                break
            rows, wg = self._fetched_plan(manifest)
        return {
            "rows": self._rows_report(rows),
            "unreadable": wg.unreadable,
            "index_errors": {**self.index_errors, **self.archived_errors},
        }

    def _failed(self) -> set[str]:
        return {n for n, st in self._states().items() if st.split("|")[0] in FAILED}

    def _fetched_plan(
        self, manifest: dict[str, Any]
    ) -> tuple[list[PlanRow], WorkspaceGraph]:
        rows, wg = self.plan(manifest)
        self.fetch([wg.trees[r.repo] for r in rows if r.action != "unaffected"])
        return self.plan(manifest)  # read again at the fetched refs

    def _states(self) -> dict[str, str]:
        rows = self.ledger.rows(self.cfg.package, self.cfg.version)
        return {
            n: f"{r.get('state')}|{bool(r.get('awaiting'))}" for n, r in rows.items()
        }

    def _round(self, rows: list[PlanRow], wg: WorkspaceGraph, failed: set[str]) -> None:
        ledger = self.ledger.rows(self.cfg.package, self.cfg.version)
        prior = {n: r for n, r in ledger.items() if n not in failed}
        todo = [
            r
            for r in rows
            if r.action != "unaffected"
            and r.ready
            and r.name not in failed
            and not self._finished(prior.get(r.name))
        ]
        todo += self._pending({r.name for r in todo}, prior, wg)
        self._run_rows(todo, wg, prior)

    def _pending(
        self, named: set[str], prior: dict[str, Any], wg: WorkspaceGraph
    ) -> list[PlanRow]:
        """Rows pushed in an earlier round or run that still wait for a release or image."""

        return [
            PlanRow(rec["identifier"], 0, action=rec["action"])
            for name, rec in prior.items()
            if name not in named
            and rec.get("state") in PUSHED
            and not self._finished(rec)
            and rec["identifier"] in wg.trees
        ]

    def _finished(self, rec: dict[str, Any] | None) -> bool:
        """No step is left for this row: the last one it needs has a receipt."""

        if rec is None:
            return False
        state = rec.get("state")
        if state in {"imaged"}:
            return True
        if self.settings.image is not None:
            return False
        return state == "released" or (state == "pushed" and not _releases(rec))

    def _rows_report(self, rows: list[PlanRow]) -> list[dict[str, Any]]:
        prior = self.ledger.rows(self.cfg.package, self.cfg.version)
        report = [self._report(r, prior.get(r.name)) for r in rows]
        planned = {r.name for r in rows}
        report += [
            self._ledger_item(rec)
            for n, rec in sorted(prior.items())
            if n not in planned
        ]
        return report

    @staticmethod
    def _ledger_item(rec: dict[str, Any]) -> dict[str, Any]:
        keys = ("repo", "action", "state", "commit", "new_version", "awaiting", "error")
        return {
            "name": rec["repo"],
            "repo": rec["identifier"],
            "level": None,
            **{k: rec.get(k) for k in keys if k != "repo"},
        }

    def _run_rows(
        self, todo: Sequence[PlanRow], wg: WorkspaceGraph, prior: dict[str, Any]
    ) -> dict[str, dict[str, Any]]:
        with cf.ThreadPoolExecutor(max_workers=max(1, self.cfg.jobs)) as ex:
            futures = {
                row.repo: ex.submit(
                    self._safe,
                    row,
                    wg.trees[row.repo],
                    prior.get(row.repo.rsplit("/", 1)[-1]),
                )
                for row in todo
            }
            return {repo: fut.result() for repo, fut in futures.items()}

    def _report(self, row: PlanRow, rec: dict[str, Any] | None) -> dict[str, Any]:
        item = row.to_dict()
        if rec is not None:
            return item | {k: rec[k] for k in REPORTED if k in rec}
        return item | {"state": _planned_state(row)}

    def _safe(
        self, row: PlanRow, tree: RepoTree, prior: dict[str, Any] | None
    ) -> dict[str, Any]:
        try:
            return self.process(row, tree, prior)
        except Exception as exc:  # one repository never stops the others
            rec = {
                **(prior or {}),
                **self._base_record(row),
                "state": "failed",
                "error": f"{type(exc).__name__}: {exc}"[:800],
            }
            self.ledger.record(rec)
            return rec

    def _base_record(self, row: PlanRow) -> dict[str, Any]:
        return {
            "package": self.cfg.package,
            "version": self.cfg.version,
            "repo": row.repo.rsplit("/", 1)[-1],
            "identifier": row.repo,
            "action": row.action,
            "release_path": row.release,
            "packages": row.packages,
            "branch": self.cfg.branch,
            "at": self.today(),
        }

    def process(
        self, row: PlanRow, tree: RepoTree, prior: dict[str, Any] | None
    ) -> dict[str, Any]:
        """Run the stages a row has not completed; each stage records its receipt."""

        rec = self._adopted(prior, tree) or self.commit_stage(row, tree)
        for states, wanted, stage in self._stages(row, tree):
            if wanted and rec["state"] in states:
                rec = stage(rec)
        return (
            self.finish(rec, tree) if self.cfg.push and rec["state"] in PUSHED else rec
        )

    def _adopted(
        self, prior: dict[str, Any] | None, tree: RepoTree
    ) -> dict[str, Any] | None:
        """The earlier record this run continues from, if there is one to continue."""

        if not prior:
            return None
        if prior.get("state") in PUSHED:
            return prior
        return prior if self._resumable(prior, tree) else None

    def _stages(
        self, row: PlanRow, tree: RepoTree
    ) -> list[tuple[set[str], bool, Callable[[dict[str, Any]], dict[str, Any]]]]:
        """The stages from a commit to a push: start states, whether it runs, the stage."""

        push = self.cfg.push
        return [
            (
                {"committed", "validation_failed"},
                True,
                lambda r: self.validate_stage(r, tree),
            ),
            (
                {"validated", "publish_failed"},
                push,
                lambda r: self.publish_stage(r, row, tree),
            ),
            ({"validated", "published"}, push, lambda r: self.push_stage(r, tree)),
        ]

    def run_step(self, request: StepRequest, manifest: dict[str, Any]) -> StepReceipt:
        """Run exactly one step of one repository and answer with its typed receipt.

        The step runs the same stage function ``apply`` runs, and only from the
        state that stage follows; any other state is refused, so a job runner
        can call the steps one by one without skipping or repeating a receipt.
        """

        rows, wg = self.plan(manifest)
        name = request.repo.rsplit("/", 1)[-1]
        tree = next((t for t in wg.trees.values() if t.name == name), None)
        if tree is None:
            raise ValueError(f"{request.repo} is not in the workspace graph")
        if request.step == "commit":
            return receipt_from(request, self._commit_step(rows, tree))
        rec = self.ledger.rows(self.cfg.package, self.cfg.version).get(name)
        stage, allowed = self._stage_of(request.step, tree)
        if rec is None or rec.get("state") not in allowed:
            have = rec.get("state") if rec else "no record"
            raise ValueError(f"{request.step} cannot run from state {have}")
        return receipt_from(request, stage(rec))

    def _commit_step(self, rows: list[PlanRow], tree: RepoTree) -> dict[str, Any]:
        row = next((r for r in rows if r.name == tree.name), None)
        if row is None or row.action == "unaffected" or not row.ready:
            raise ValueError(f"{tree.identifier} has nothing ready to commit")
        return self.commit_stage(row, tree)

    def act(
        self, action: str, manifest: dict[str, Any], step: str = "", repo: str = ""
    ) -> dict[str, Any]:
        """One of preview, apply, status or step, as one result mapping."""

        if action == "step":
            request = StepRequest(step, self.cfg.package, self.cfg.version, repo)
            return {"receipt": self.run_step(request, manifest).to_dict(), "rows": []}
        runs = {"preview": self.preview, "apply": self.apply}
        return runs.get(action, lambda m: self.status())(manifest)

    def _stage_of(
        self, step: str, tree: RepoTree
    ) -> tuple[Callable[[dict[str, Any]], dict[str, Any]], set[str]]:
        stub = lambda rec: PlanRow(rec["identifier"], 0, action=rec["action"])  # noqa: E731
        table: dict[
            str, tuple[Callable[[dict[str, Any]], dict[str, Any]], set[str]]
        ] = {
            "validate": (
                lambda r: self.validate_stage(r, tree),
                {"committed", "validation_failed"},
            ),
            "publish": (
                lambda r: self.publish_stage(r, stub(r), tree),
                {"validated", "publish_failed"},
            ),
            "push": (lambda r: self.push_stage(r, tree), {"validated", "published"}),
            "release": (
                lambda r: self.release_stage(r, tree),
                {"pushed", "release_failed"},
            ),
            "image": (
                lambda r: self.image_stage(r, tree),
                {"pushed", "released", "image_failed"},
            ),
        }
        return table[step]

    def finish(self, rec: dict[str, Any], tree: RepoTree) -> dict[str, Any]:
        """After the push: the release is confirmed, then the image is built."""

        if rec["state"] in {"pushed", "release_failed"} and _releases(rec):
            rec = self.release_stage(rec, tree)
        ready = rec["state"] == "released" or (
            rec["state"] in {"pushed", "image_failed"} and not _releases(rec)
        )
        if ready and self.settings.image is not None:
            rec = self.image_stage(rec, tree)
        return rec

    def _resumable(self, rec: dict[str, Any], tree: RepoTree) -> bool:
        """A committed row is adopted only while its commit is still the branch tip."""

        if rec.get("state") not in ADOPTABLE:
            return False
        tip = self.run(
            ["git", "rev-parse", "--verify", "-q", f"refs/heads/{rec['branch']}"],
            cwd=tree.path,
        )
        return tip.returncode == 0 and tip.stdout.strip() == rec.get("commit")

    # ------------------------------------------------------------ commit stage
    def _worktree(self, tree: RepoTree) -> Path:
        leaf = self.cfg.branch.replace("/", "-")
        return self.cfg.worktree_root / tree.name / leaf

    def _git(
        self, tree: RepoTree | Path, *args: str, timeout: int | None = None
    ) -> Completed:
        cwd = tree.path if isinstance(tree, RepoTree) else tree
        return self.run(["git", *args], cwd=cwd, timeout=timeout)

    def _drop_worktree(self, tree: RepoTree, wt: Path, *, branch: bool) -> None:
        if wt.exists():
            self._git(tree, "worktree", "remove", "--force", str(wt))
        if branch:
            self._git(tree, "branch", "-D", self.cfg.branch)

    def _orphan_commit(self, tree: RepoTree, base: str) -> str | None:
        """A commit of ours on the branch that no ledger row records (crash between)."""

        tip = self._git(
            tree, "rev-parse", "--verify", "-q", f"refs/heads/{self.cfg.branch}"
        )
        if tip.returncode:
            return None
        parent = self._git(tree, "rev-parse", f"{tip.stdout.strip()}^")
        origin = self._git(tree, "rev-parse", f"origin/{base}")
        same_base = (
            parent.returncode == 0 and parent.stdout.strip() == origin.stdout.strip()
        )
        return tip.stdout.strip() if same_base else None

    def commit_stage(self, row: PlanRow, tree: RepoTree) -> dict[str, Any]:
        base = tree.default_branch()
        wt = self._worktree(tree)
        self._drop_worktree(tree, wt, branch=False)
        orphan = self._orphan_commit(tree, base)
        if orphan:
            rec = {
                **self._base_record(row),
                "state": "committed",
                "base": base,
                "commit": orphan,
                "new_version": row.new_version,
                "adopted": True,
            }
            self._add_worktree(tree, wt, base, existing=True)
            self.ledger.record(rec)
            return rec
        self._git(tree, "branch", "-D", self.cfg.branch)
        self._add_worktree(tree, wt, base, existing=False)
        try:
            rec = self._commit_record(row, tree, wt, base)
        except Exception:
            self._drop_worktree(tree, wt, branch=True)
            raise
        self.ledger.record(rec)
        return rec

    def _add_worktree(
        self, tree: RepoTree, wt: Path, base: str, *, existing: bool
    ) -> None:
        wt.parent.mkdir(parents=True, exist_ok=True)
        args = ["worktree", "add", str(wt)]
        args += (
            [self.cfg.branch] if existing else ["-b", self.cfg.branch, f"origin/{base}"]
        )
        res = self._git(tree, *args)
        if res.returncode:
            raise RuntimeError("worktree add: " + res.output[-400:])

    def _commit_record(
        self, row: PlanRow, tree: RepoTree, wt: Path, base: str
    ) -> dict[str, Any]:
        if row.action == "release-only" and not row.bump:
            return self._as_is(row, wt, base)
        return self._commit_in(row, tree, wt, base)

    def _commit_in(
        self, row: PlanRow, tree: RepoTree, wt: Path, base: str
    ) -> dict[str, Any]:
        self._apply_edits(row, wt)
        sourced = row.action in {"range", "release-only"}
        if sourced:
            self._prepare(row, tree, wt)
        self._relock(row, wt)
        new_version, warnings = self._source_change(row, wt) if sourced else (None, [])
        self._hooks(wt)
        sha = self._commit(row, tree, wt, new_version)
        return {
            **self._base_record(row),
            "state": "committed",
            "base": base,
            "commit": sha,
            "commit_receipt": {"commit": sha, "exit": 0, "at": self.today()},
            "new_version": new_version,
            "warnings": warnings,
            "edits": [{**r.to_dict(), "new_spec": s} for r, s in row.edits],
        }

    def _source_change(self, row: PlanRow, wt: Path) -> tuple[str, list[str]]:
        """The repository's own bump, its lock and its spec status."""

        new_version, warnings = self._bump(row, wt)
        self._relock_plain(row, wt)
        self._spec_status(wt)
        return new_version, warnings

    def _as_is(self, row: PlanRow, wt: Path, base: str) -> dict[str, Any]:
        """Main already carries a version the index does not serve: release it, change nothing."""

        sha = self.run(["git", "rev-parse", "HEAD"], cwd=wt).stdout.strip()
        return {
            **self._base_record(row),
            "state": "committed",
            "base": base,
            "commit": sha,
            "commit_receipt": {"commit": sha, "exit": 0, "at": self.today()},
            "new_version": row.new_version,
            "as_is": True,
            "warnings": [],
            "edits": [],
        }

    def _apply_edits(self, row: PlanRow, wt: Path) -> None:
        by_file: dict[str, list[tuple[Any, str]]] = {}
        for ref, spec in row.edits:
            by_file.setdefault(ref.file, []).append((ref, spec))
        for rel, items in by_file.items():
            path = wt / rel
            text = path.read_text(encoding="utf-8")
            for ref, spec in items:
                updated = edit_reference(rel, text, ref, spec)
                if updated == text and ref.spec != spec:
                    raise RuntimeError(
                        f"{rel}: the reference to {ref.package} did not apply"
                    )
                text = updated
            path.write_text(text, encoding="utf-8")

    def _values(
        self, row: PlanRow, tree: RepoTree, wt: Path, **extra: str
    ) -> dict[str, str]:
        return {
            "repo": row.repo,
            "name": tree.name,
            "lane": f"propagate-{tree.name}",
            "worktree": str(wt),
            "package": self.cfg.package,
            "version": self.cfg.version,
            "candidate": self.cfg.candidate,
            "commit": "",
            "branch": self.cfg.branch,
            **extra,
        }

    def _prepare(self, row: PlanRow, tree: RepoTree, wt: Path) -> None:
        spec = self.settings.prepare
        if spec is None:
            return
        spec.verify_reviewed()
        res = self.run(
            spec.render(**self._values(row, tree, wt)), cwd=wt, timeout=spec.timeout
        )
        if res.returncode:
            raise RuntimeError("prepare failed: " + res.output[-400:])

    def _relock(self, row: PlanRow, wt: Path) -> None:
        """Relock each moved package; a lock that misses the version fails the row."""

        for move in row.moves:
            lock = wt / LOCK_FILES.get(move.ecosystem, "")
            argv = self.settings.relock.get(move.ecosystem)
            if not argv or not lock.is_file():
                continue
            res = self.run(
                [p.format(package=move.package) for p in argv], cwd=wt, timeout=1200
            )
            if res.returncode:
                raise RuntimeError(f"relock failed: {res.output[-400:]}")
            if move.ecosystem == "python" and move.available:
                self._verify_lock(lock, move.package, move.version)

    @staticmethod
    def _verify_lock(lock: Path, package: str, version: str) -> None:
        got = locked_version(lock.read_text(encoding="utf-8"), package)
        if not got or parse_version(got) < parse_version(version):
            raise RuntimeError(
                f"uv.lock resolved {package} {got or 'nothing'}, need >={version}"
            )

    def _bump(self, row: PlanRow, wt: Path) -> tuple[str, list[str]]:
        current, new = row.version, _planned_version(row)
        if not current:
            raise RuntimeError("the repository declares no version to bump from")
        name = _pyproject(wt).get("project", {}).get("name")
        warnings = bump_version(self.run, wt, current, new, name)
        self._verify_bumped(wt, current, new)
        what = ", ".join(dict.fromkeys(f"`{m.package}` {m.version}" for m in row.moves))
        add_changelog_entry(
            wt, new, f"Follow {what}; ranges and `uv.lock` updated.", self.today()
        )
        return new, warnings

    @staticmethod
    def _verify_bumped(wt: Path, current: str, new: str) -> None:
        """A bump that left a package at its old version would release a taken version."""

        from repository_manager.development.workspace_metadata import (
            read_project_metadata,
        )

        record = read_project_metadata("repo:bumped", wt, fallback_version="0.0.0")
        if any(p.version.value == current for p in record.packages):
            raise RuntimeError(
                f"the bump to {new} left a package at {current}: "
                "the declared version files do not match its manifest"
            )

    def _relock_plain(self, row: PlanRow, wt: Path) -> None:
        """The bump changed the package's own version: relock so the lock records it."""

        for argv in self._self_relocks(wt):
            res = self.run(_with_package(argv, row.name), cwd=wt, timeout=1200)
            if res.returncode:
                raise RuntimeError("relock after the bump failed: " + res.output[-400:])

    def _self_relocks(self, wt: Path) -> list[tuple[str, ...]]:
        """The declared own-version relock of every lock file the repository has."""

        declared = (self.settings.relock_self.get(eco) for eco in LOCK_FILES)
        return [
            argv
            for argv, lock in zip(declared, LOCK_FILES.values(), strict=True)
            if argv and (wt / lock).is_file()
        ]

    def _spec_status(self, wt: Path) -> None:
        if (wt / "specs").is_dir():
            res = self.run(
                ["pipelines-hook", "spec-status", "--write"], cwd=wt, timeout=900
            )
            if res.returncode:
                raise RuntimeError(
                    "pipelines-hook spec-status --write failed: " + res.output[-400:]
                )

    def _hooks(self, wt: Path) -> None:
        hook_cfg = next(
            (
                c
                for c in (".pre-commit-config.yaml", ".config/pre-commit.yaml")
                if (wt / c).is_file()
            ),
            None,
        )
        if hook_cfg is None:
            return
        have = self.run(["pre-commit", "--version"], cwd=wt).returncode == 0
        cmd = (["pre-commit"] if have else ["uvx", "pre-commit"]) + [
            "run",
            "--all-files",
        ]
        if hook_cfg != ".pre-commit-config.yaml":
            cmd += ["--config", hook_cfg]
        with self._precommit_lock:  # pre-commit's cache is not concurrency-safe
            for _ in range(3):  # autofixing hooks settle on a re-run
                res = self.run(cmd, cwd=wt, timeout=1800)
                if res.returncode == 0:
                    return
        raise RuntimeError("pre-commit failed: " + res.output[-400:])

    def _changed_files(self, wt: Path) -> list[str]:
        out = self.run(
            ["git", "status", "--porcelain", "--untracked-files=all"], cwd=wt
        ).stdout
        files = [
            line[3:].strip().split(" -> ")[-1].strip('"') for line in out.splitlines()
        ]
        return sorted(set(filter(None, files)))

    def _commit(
        self, row: PlanRow, tree: RepoTree, wt: Path, new_version: str | None
    ) -> str:
        changed = self._changed_files(wt)
        bad = [f for f in changed if TRANSIENT.search(f)]
        if bad:
            raise RuntimeError("transient artifacts in diff: " + ", ".join(bad))
        if not changed:
            raise RuntimeError("nothing changed")
        name = self.run(["git", "config", "user.name"], cwd=tree.path).stdout.strip()
        email = self.run(["git", "config", "user.email"], cwd=tree.path).stdout.strip()
        if not name or not email or name.lower() == "claude":
            raise RuntimeError(f"refusing commit identity {name!r}")
        self.run(["git", "add", "--", *changed], cwd=wt)
        res = self.run(
            [
                "git",
                "-c",
                f"user.name={name}",
                "-c",
                f"user.email={email}",
                "commit",
                "-q",
                "-m",
                self._message(row, new_version),
            ],
            cwd=wt,
        )
        if res.returncode:
            raise RuntimeError("commit failed: " + res.output[-400:])
        return self.run(["git", "rev-parse", "HEAD"], cwd=wt).stdout.strip()

    def _message(self, row: PlanRow, new_version: str | None) -> str:
        moves = ", ".join(dict.fromkeys(f"{m.package}>={m.version}" for m in row.moves))
        if row.action == "release-only":
            subject = f"chore: release for {moves} ({new_version})"
            body = f"The source admits {moves} but the published release does not; bump to {new_version}."
        elif row.action == "range":
            subject = f"chore: require {moves} ({new_version})"
            body = f"Move the ranges to the contract of {moves}, relock uv.lock and bump to {new_version}."
        else:
            subject = f"chore: relock {moves}"
            body = f"Every range already admits {moves}; relock only, no new package version."
        msg = f"{subject}\n\n{body}\n\nSpec: {self.cfg.spec}"
        return msg + ("\n" + "\n".join(self.cfg.trailers) if self.cfg.trailers else "")

    # --------------------------------------------------------- validate stage
    def _ensure_worktree(self, rec: dict[str, Any], tree: RepoTree) -> Path:
        wt = self._worktree(tree)
        head = self.run(["git", "rev-parse", "HEAD"], cwd=wt) if wt.exists() else None
        if head is None or head.returncode or head.stdout.strip() != rec["commit"]:
            self._drop_worktree(tree, wt, branch=False)
            self._add_worktree(tree, wt, rec["base"], existing=True)
        return wt

    def validate_stage(self, rec: dict[str, Any], tree: RepoTree) -> dict[str, Any]:
        """Run the repository's own tests against the committed candidate."""

        spec = self.settings.executor
        if spec is None:
            return {**rec, "validation": "no executor configured"}
        wt = self._ensure_worktree(rec, tree)
        spec.verify_reviewed()
        row = PlanRow(rec["identifier"], 0)
        argv = spec.render(**self._values(row, tree, wt, commit=rec["commit"]))
        res = self.run(argv, cwd=wt, timeout=spec.timeout)
        receipt = self._receipt(argv, rec["commit"], res)
        out = {
            **rec,
            "state": "validated" if res.returncode == 0 else "validation_failed",
            "receipt": receipt,
        }
        out.pop("validation", None)
        self.ledger.record(out)
        return out

    # ---------------------------------------------------------- publish stage
    def publish_stage(
        self, rec: dict[str, Any], row: PlanRow, tree: RepoTree
    ) -> dict[str, Any]:
        """Publish the validated artifact through the declared command, before any push.

        Pushing a new version to a repository with the shared pipeline releases it
        by itself, so with a declared local publish the artifact goes out first
        and the pipeline's auto-tag then finds the version already served. A row
        without a version change, or without a declared command, skips this step.
        """

        spec = self.settings.publish
        if spec is None or row.action not in {"range", "release-only"}:
            return rec
        if rec.get("receipt", {}).get("commit") != rec["commit"]:
            raise RuntimeError("no validation receipt bound to this commit")
        self._refuse_below_served(rec, strict=True)
        return self._declared(
            spec, rec, tree, "publish_receipt", ("published", "publish_failed")
        )

    def _refuse_below_served(self, rec: dict[str, Any], *, strict: bool) -> None:
        """Refuse a version that is not above the highest one the index serves.

        One place for the declared publish and the push that releases through
        the shared pipeline. A publish also refuses a number already served
        (``strict``); a push may follow a publish of the same number.
        """

        new = rec.get("new_version")
        names = rec.get("packages") or []
        if not new or not names:
            return
        found, errors = self.index(names)
        for name in names:
            if name in errors:
                raise RuntimeError(f"refusing {new}: the index of {name} was not read")
            served = found.get(normalize(name))
            if served is None:
                continue
            top = parse_version(served.top)
            if parse_version(new) < top or (strict and parse_version(new) == top):
                raise RuntimeError(
                    f"refusing {new}: the index serves {served.top} of {name}"
                )

    def _declared(
        self,
        spec: CommandSpec,
        rec: dict[str, Any],
        tree: RepoTree,
        key: str,
        states: tuple[str, str],
        *,
        digest: bool = False,
    ) -> dict[str, Any]:
        """Run one declared command in the validated worktree; the receipt binds the commit."""

        wt = self._ensure_worktree(rec, tree)
        spec.verify_reviewed()
        row = PlanRow(rec["identifier"], 0)
        values = self._values(
            row,
            tree,
            wt,
            commit=rec["commit"],
            new_version=str(rec.get("new_version") or ""),
            digest=str((rec.get("release_receipt") or {}).get("digest") or ""),
        )
        argv = spec.render(**values)
        res = self.run(argv, cwd=wt, timeout=spec.timeout)
        receipt = self._receipt(argv, rec["commit"], res)
        if digest:
            receipt["digest"] = digest_of(res.stdout)
        failed = res.returncode != 0 or (digest and not receipt["digest"])
        if failed and not res.returncode:
            receipt["cause"] = "the command reported no sha256 digest"
        out = {**rec, "state": states[int(failed)], key: receipt}
        self.ledger.record(out)
        return out

    def _receipt(
        self, argv: Sequence[str], commit: str, res: Completed
    ) -> dict[str, Any]:
        receipt: dict[str, Any] = {
            "commit": commit,
            "command_sha256": hashlib.sha256(
                json.dumps(list(argv)).encode()
            ).hexdigest(),
            "exit": res.returncode,
            "at": self.today(),
        }
        if res.returncode:
            receipt["cause"] = res.output[-1500:]
        return receipt

    # ------------------------------------------------------------- push stage
    def push_stage(self, rec: dict[str, Any], tree: RepoTree) -> dict[str, Any]:
        """Push the validated commit to the default branch, fast-forward only."""

        base = rec["base"]
        if rec.get("receipt", {}).get("commit") != rec["commit"]:
            raise RuntimeError("no validation receipt bound to this commit")
        self._refuse_below_served(rec, strict=False)
        wt = self._ensure_worktree(rec, tree)
        self.run(["git", "fetch", "-q", "origin", base], cwd=wt, timeout=600)
        ff = self.run(
            ["git", "merge-base", "--is-ancestor", f"origin/{base}", rec["commit"]],
            cwd=wt,
        )
        if ff.returncode:
            self._drop_worktree(tree, wt, branch=True)
            out = {
                **rec,
                "state": "stale",
                "error": f"origin/{base} moved since validation; rerun",
            }
            self.ledger.record(out)
            return out
        res = self.run(
            ["git", "push", "origin", f"{rec['commit']}:refs/heads/{base}"],
            cwd=wt,
            timeout=900,
        )
        if res.returncode:
            raise RuntimeError("push failed: " + res.output[-400:])
        out = {
            **rec,
            "state": "pushed",
            "pushed_at": self.today(),
            "push_receipt": {"commit": rec["commit"], "exit": 0, "at": self.today()},
        }
        self.ledger.record(out)
        self._drop_worktree(tree, wt, branch=False)
        return out

    # ------------------------------------------------------------ release stage
    def release_stage(self, rec: dict[str, Any], tree: RepoTree) -> dict[str, Any]:
        """Confirm the version is out: the index serves it, bound to the commit.

        Where the shared pipeline releases a push, or the artifact went out
        before the push, the step only asks the index. Where neither does and
        a ``release`` command is declared, that command releases the pushed
        commit and reports the artifact digest. A version the index does not
        serve yet leaves the row as pushed for the next run: nothing polls.
        """

        spec = self.settings.release
        hosted = rec.get("release_path") == "hosted-on-push" or rec.get(
            "publish_receipt"
        )
        if spec is not None and not hosted:
            return self._declared(
                spec,
                rec,
                tree,
                "release_receipt",
                ("released", "release_failed"),
                digest=True,
            )
        served = self._served(rec)
        if served is None:
            out = {
                **rec,
                "awaiting": f"the index does not serve {rec['new_version']} yet",
            }
            self.ledger.record(out)
            return out
        receipt = {
            "commit": rec["commit"],
            "digest": served,
            "exit": 0,
            "at": self.today(),
        }
        out = {**rec, "state": "released", "release_receipt": receipt}
        out.pop("awaiting", None)
        self.ledger.record(out)
        return out

    def _served(self, rec: dict[str, Any]) -> str | None:
        """The digest the index serves for the new version, or ``None`` when it does not."""

        found, _ = self.index(list(rec.get("packages") or []))
        for pub in found.values():
            if pub.version == rec.get("new_version") and pub.digests:
                return pub.digests[0]
        return None

    # ------------------------------------------------------------- image stage
    def image_stage(self, rec: dict[str, Any], tree: RepoTree) -> dict[str, Any]:
        """Build the image for the pushed commit through the declared command."""

        spec = self.settings.image
        assert spec is not None
        return self._declared(
            spec, rec, tree, "image_receipt", ("imaged", "image_failed"), digest=True
        )

    # ----------------------------------------------------------------- status
    def status(self) -> dict[str, Any]:
        rows = self.ledger.rows(self.cfg.package, self.cfg.version)
        report = [
            {
                "repo": name,
                "state": r.get("state"),
                "action": r.get("action"),
                "commit": r.get("commit"),
                "new_version": r.get("new_version"),
                "error": r.get("error") or (r.get("receipt") or {}).get("cause"),
            }
            for name, r in sorted(rows.items())
        ]
        return {"rows": report, "unreadable": {}}


# ------------------------------------------------------------------------- drift
def _published_row(
    owner: str, name: str, pub: Published, pname: str, spec: str, version: str
) -> dict[str, Any]:
    return {
        "surface": "published",
        "repo": owner,
        "package": pname,
        "kind": "requires_dist",
        "file": f"{name} {pub.version}".strip(),
        "line": 0,
        "spec": spec,
        "version": None,
        "released": version,
        "published": version,
        "reason": f"the published release of {name} requires {pname}{spec}",
    }


def _published_behind(
    wg: WorkspaceGraph,
    published: Mapping[str, Published],
    latest: Mapping[tuple[str, str], str],
) -> list[dict[str, Any]]:
    """Latest published releases that require a range excluding a package's latest release."""

    out = []
    for (eco, name), owner in sorted(wg.owners.items()):
        pub = published.get(name) if eco == "python" else None
        if pub is None:
            continue
        for (peco, pname), version in sorted(latest.items()):
            spec = pub.range_of(pname) if peco == "python" and pname != name else None
            if spec is not None and not admits(spec, version, peco):
                out.append(_published_row(owner, name, pub, pname, spec, version))
    return out


def _drift_of_tree(
    tree: RepoTree,
    names: dict[str, set[str]],
    wg: WorkspaceGraph,
    latest: Mapping[tuple[str, str], str],
    images: Mapping[str, str],
    published: Mapping[str, Published],
) -> list[dict[str, Any]]:
    out = []
    for ref in scan_tree(tree, names):
        current = (
            images.get(ref.package)
            if ref.ecosystem == "image"
            else latest.get((ref.ecosystem, ref.package))
        )
        owner = wg.owners.get((ref.ecosystem, ref.package))
        item = drift_of(ref, current) if current and owner != ref.repo else None
        if item:
            pub = published.get(ref.package)
            out.append(
                {
                    **item.to_dict(),
                    "surface": "deployed" if ref.kind == "image-tag" else "main",
                    "published": pub.version if pub else None,
                }
            )
    return out


def _latest_releases(
    wg: WorkspaceGraph, published: Mapping[str, Published]
) -> dict[tuple[str, str], str]:
    return {
        k: published[k[1]].version if k[0] == "python" and k[1] in published else v
        for k, v in wg.released.items()
    }


def _count_by_surface(found: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for d in found:
        key = f"{d['surface']}:{d['kind']}"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def seed_differences(manifest: Mapping[str, Any], seed: Path) -> dict[str, Any]:
    """How the packaged seed differs from the public projection of the canonical manifest.

    Compared by repository identifier, so a seed that fell behind (a missing
    repository, one that is gone) or carries a private entry is named instead
    of drifting silently.
    """

    from repository_manager.workspace_manifest import (
        _repository_entries,
        project_portable_seed,
    )

    ours = {
        e.identifier for e in _repository_entries(project_portable_seed(dict(manifest)))
    }
    theirs = {
        e.identifier
        for e in _repository_entries(load_manifest(seed) if seed.is_file() else {})
    }
    return {
        "seed": str(seed.name),
        "in_sync": ours == theirs,
        "missing_in_seed": sorted(ours - theirs),
        "extra_in_seed": sorted(theirs - ours),
    }


def _seed_report(
    manifest: Mapping[str, Any], seed: Path | None
) -> dict[str, Any] | None:
    return seed_differences(manifest, seed) if seed else None


def _drift_names(
    latest: Mapping[tuple[str, str], str],
    images: Mapping[str, str],
    wanted: set[str],
) -> dict[str, set[str]]:
    keys = [k for k in latest if not wanted or k[1] in wanted]
    return sought_names(keys, wanted or images)


def drift_report(
    manifest: dict[str, Any],
    root: Path,
    *,
    source: str = "origin",
    packages: Sequence[str] = (),
    index: Callable[
        [Sequence[str]], tuple[dict[str, Published], dict[str, str]]
    ] = fetch_published,
    run: Runner = subprocess_runner,
    seed: Path | None = None,
) -> dict[str, Any]:
    """References behind the latest release, on three surfaces.

    ``main``       a range or pin in a repository's files at its default branch;
    ``published``  the requirements the latest published release of a package carries;
    ``deployed``   an image tag a deployment manifest runs.
    """

    archived, archived_errors = archived_identifiers(manifest, run)
    trees, missing = discover_trees(manifest, root, source, archived)
    wg = read_workspace_graph(trees)
    published, index_errors = index([n for eco, n in wg.owners if eco == "python"])
    latest = _latest_releases(wg, published)
    images = {normalize(t.name): v for t in trees if (v := t.latest_tag())}
    wanted = {normalize(p) for p in packages}
    names = _drift_names(latest, images, wanted)
    found: list[dict[str, Any]] = []
    for tree in trees:
        found.extend(_drift_of_tree(tree, names, wg, latest, images, published))
    if not wanted:
        found.extend(_published_behind(wg, published, latest))
    found.sort(key=lambda d: (d["surface"], d["repo"], d["file"], d["line"]))
    return {
        "rows": found,
        "counts": _count_by_surface(found),
        "unreadable": wg.unreadable,
        "missing_checkouts": missing,
        "index_errors": {**index_errors, **archived_errors},
        "seed": _seed_report(manifest, seed),
    }


def _no_index(names: Sequence[str]) -> tuple[dict[str, Published], dict[str, str]]:
    return {}, {}


def load_manifest(path: Path) -> dict[str, Any]:
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


ROLLOUT_ACTIONS = ("preview", "apply", "status", "drift", "step")


def summarize(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in rows:
        key = f"{r.get('state') or r.get('action') or '?'}"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _admit(action: str, version: str) -> None:
    if action not in ROLLOUT_ACTIONS:
        raise ValueError(
            f"unknown rollout action {action!r}; expected one of {ROLLOUT_ACTIONS}"
        )
    if action != "drift" and not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError(f"version must be MAJOR.MINOR.PATCH, got {version!r}")


def _packaged_seed() -> Path:
    from repository_manager.workspace_manifest import default_packaged_seed_path

    return default_packaged_seed_path()


def _default_manifest_path() -> Path:
    from repository_manager.workspace_manifest import default_runtime_manifest_path

    return default_runtime_manifest_path()


def run_rollout_action(
    action: str,
    *,
    package: str = "",
    version: str = "",
    manifest_path: Path | None = None,
    runner: Runner = subprocess_runner,
    ledger: Ledger | None = None,
    config_path: Path | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Shared CLI/MCP core: one admission path for every rollout action."""

    _admit(action, version)
    manifest = load_manifest(manifest_path or _default_manifest_path())
    root = Path(options.get("workspace_root") or Path.cwd())
    given = options.pop("index", fetch_published)
    index = given if options.pop("published", True) else _no_index
    if action == "drift":
        result = drift_report(
            manifest,
            root,
            source=options.get("source", "origin"),
            packages=[package] if package else [],
            index=index,
            run=runner,
            seed=_packaged_seed(),
        )
        return {"action": action, **result}
    settings = load_propagation_config(config_path)
    options.setdefault("jobs", settings.jobs)
    step, repo = options.pop("step", ""), options.pop("repo", "")
    cfg = RolloutConfig(package=normalize(package), version=version, **options)
    engine = Rollout(cfg, runner=runner, ledger=ledger, settings=settings, index=index)
    result = engine.act(action, manifest, step, repo)
    return {
        "action": action,
        "package": cfg.package,
        "version": version,
        "branch": cfg.branch,
        "push": cfg.push,
        "ledger": str(engine.ledger.path),
        "counts": summarize(result["rows"]),
        **result,
    }
