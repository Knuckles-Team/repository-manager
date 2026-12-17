"""The real workspace graph and the propagation plan (RM-RELEASE-R010, R011, R012).

The dependency graph, the transitive closure of dependents and the dependency
first levels come from the existing planner (``development.workspace_*``);
this module only feeds it the real workspace: repositories read at a git ref,
workspace-owned dependencies only, and every repository the metadata readers
cannot read reported rather than dropped.

The plan chooses the cheapest sufficient action per dependent:

``range``      a range excludes the version, or the floor must rise: edit the
               range, relock, bump through the repository's own tool, release.
``lock-only``  every range already admits the version: relock and rebuild the
               image; no source change, no new package version.
``release-only`` the source already admits the version, but the repository's latest
               published release does not: bump and release it, no range edit.
``unaffected`` nothing references a version that is behind.
"""

from __future__ import annotations

import re
import subprocess  # nosec B404 -- argv lists only, no shell
import tempfile
import tomllib
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from repository_manager.development.workspace_metadata import (
    MetadataInventory,
    read_project_metadata,
)
from repository_manager.development.workspace_release import (
    DependencyGraph,
    ProjectRecord,
)
from repository_manager.development.workspace_selection import (
    InclusionMode,
    SelectionPolicy,
    derive_selected_closure,
)
from repository_manager.rollout_refs import (
    DEFAULT_POLICY,
    IMAGE,
    MAX_FILE_BYTES,
    NODE,
    PYTHON,
    RUST,
    BumpPolicy,
    Reference,
    admits,
    bump_part,
    classify,
    default_breaking,
    new_spec,
    normalize,
    parse_version,
    scan_file,
)

MANIFEST_FILES = ("pyproject.toml", "Cargo.toml", "package.json")


def _git(
    path: Path, *args: str, check: bool = False
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # nosec B603 B607 -- fixed argv, no shell
        ["git", "-C", str(path), *args],
        capture_output=True,
        text=True,
        check=check,
    )


def _split_batch(data: bytes, rels: Sequence[str]) -> dict[str, str | None]:
    """Parse ``git cat-file --batch`` output: a header line, the content, a newline."""

    out: dict[str, str | None] = {}
    pos = 0
    for rel in rels:
        end = data.find(b"\n", pos)
        if end < 0:
            out[rel] = None
            continue
        header = data[pos:end].split()
        pos = end + 1
        if len(header) != 3 or header[1] != b"blob":
            out[rel] = None
            continue
        size = int(header[2])
        out[rel] = data[pos : pos + size].decode("utf-8", errors="replace")
        pos += size + 1
    return out


# ------------------------------------------------------------------------- trees
@dataclass
class RepoTree:
    """One repository read at a ref (``None``: the tracked files on disk)."""

    identifier: str
    path: Path
    ref: str | None = None
    _files: list[str] | None = field(default=None, repr=False)

    @property
    def name(self) -> str:
        return self.identifier.rsplit("/", 1)[-1]

    def files(self) -> list[str]:
        if self._files is None:
            if self.ref:
                res = _git(self.path, "ls-tree", "-r", "--name-only", "-z", self.ref)
            else:
                res = _git(self.path, "ls-files", "-z")
            self._files = (
                [f for f in res.stdout.split("\0") if f] if res.returncode == 0 else []
            )
        return self._files

    def read_many(self, rels: Sequence[str]) -> dict[str, str | None]:
        """Several files through one ``git cat-file --batch`` instead of one process each."""

        if not self.ref:
            return {rel: self.read(rel) for rel in rels}
        proc = subprocess.run(  # nosec B603 B607 -- fixed argv, no shell
            ["git", "-C", str(self.path), "cat-file", "--batch"],
            input="".join(f"{self.ref}:{rel}\n" for rel in rels).encode(),
            capture_output=True,
            check=False,
        )
        return _split_batch(proc.stdout, rels)

    def read(self, rel: str) -> str | None:
        if self.ref:
            res = _git(self.path, "show", f"{self.ref}:{rel}")
            return res.stdout if res.returncode == 0 else None
        target = self.path / rel
        try:
            if target.stat().st_size > MAX_FILE_BYTES:
                return None
            return target.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    def latest_tag(self) -> str | None:
        res = _git(self.path, "tag", "--list", "v[0-9]*", "--sort=-v:refname")
        for tag in res.stdout.split():
            if tag[1:].replace(".", "").isdigit():
                return tag[1:]
        return None

    def default_branch(self) -> str:
        res = _git(self.path, "symbolic-ref", "--short", "refs/remotes/origin/HEAD")
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().split("/", 1)[-1]
        for cand in ("main", "master"):
            if (
                _git(
                    self.path,
                    "rev-parse",
                    "--verify",
                    "-q",
                    f"refs/remotes/origin/{cand}",
                ).returncode
                == 0
            ):
                return cand
        return "main"


def resolve_ref(path: Path, source: str) -> str | None:
    """``origin/<default>`` for ``source='origin'``; ``None`` reads the working tree."""

    if source != "origin":
        return None
    tree = RepoTree("x", path)
    ref = f"origin/{tree.default_branch()}"
    return (
        ref if _git(path, "rev-parse", "--verify", "-q", ref).returncode == 0 else None
    )


def forge_slugs(manifest: Mapping[str, Any]) -> dict[str, tuple[str, str]]:
    """Manifest identifier -> (owner, name) for every repository hosted on GitHub."""

    out: dict[str, tuple[str, str]] = {}

    def walk(node: Any, parent: tuple[str, ...]) -> None:
        if not isinstance(node, dict):
            return
        for repo in node.get("repositories", []) or []:
            url = str(repo.get("url", "")).strip().rstrip("/")
            m = re.match(r"https://github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?$", url)
            if m:
                out["/".join((*parent, m.group(2)))] = (m.group(1), m.group(2))
        for key, child in (node.get("subdirectories", {}) or {}).items():
            walk(child, (*parent, key))

    walk(manifest, ())
    return out


def discover_trees(
    manifest: Mapping[str, Any],
    root: Path,
    source: str = "origin",
    exclude: Collection[str] = (),
) -> tuple[list[RepoTree], list[str]]:
    """Every manifest repository with a checkout, plus the identifiers without one.

    ``exclude`` holds identifiers the forge reports archived: they are neither
    in the graph nor reported missing.
    """

    from repository_manager.workspace_manifest import _repository_entries

    trees: list[RepoTree] = []
    missing: list[str] = []
    for entry in _repository_entries(dict(manifest)):
        if entry.identifier in exclude:
            continue
        path = root / entry.identifier
        if not (path / ".git").exists():
            missing.append(entry.identifier)
            continue
        trees.append(RepoTree(entry.identifier, path, resolve_ref(path, source)))
    return sorted(trees, key=lambda t: t.identifier), sorted(missing)


# ------------------------------------------------------------------------- graph
@dataclass
class WorkspaceGraph:
    trees: dict[str, RepoTree]
    graph: DependencyGraph
    unreadable: dict[str, str]
    released: dict[tuple[str, str], str]
    owners: dict[tuple[str, str], str]
    versions: dict[str, str]

    def packages_of(self, identifier: str) -> list[tuple[str, str]]:
        return sorted(k for k, owner in self.owners.items() if owner == identifier)


def _is_python_package(text: str) -> bool:
    try:
        return "project" in tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return True  # unreadable is reported by the reader, not skipped here


def _read_manifest(tree: RepoTree, name: str) -> ProjectRecord | None:
    """One manifest of one repository, or ``None`` when it declares no package."""

    text = tree.read(name) if name in tree.files() else None
    if text is None or (name == "pyproject.toml" and not _is_python_package(text)):
        return None
    with tempfile.TemporaryDirectory(prefix="rm-graph-") as tmp:
        (Path(tmp) / name).write_text(text, encoding="utf-8")
        return read_project_metadata(
            f"repo:{tree.identifier}", Path(tmp), fallback_version=tree.latest_tag()
        )


def _read_project(tree: RepoTree, unreadable: dict[str, str]) -> ProjectRecord | None:
    """Merge the manifests that read; report each one that does not."""

    records: list[ProjectRecord] = []
    for name in MANIFEST_FILES:
        try:
            record = _read_manifest(tree, name)
        except Exception as exc:  # one unreadable manifest never blocks the rest
            unreadable[f"{tree.identifier}#{name}"] = f"{type(exc).__name__}: {exc}"[
                :200
            ]
            continue
        if record is not None:
            records.append(record)
    if not records:
        return None
    return ProjectRecord(
        repository_id=records[0].repository_id,
        packages=tuple(p for r in records for p in r.packages),
        metadata_files=tuple(sorted({f for r in records for f in r.metadata_files})),
    )


def _only_workspace(
    project: ProjectRecord, owners: Mapping[tuple[str, str], str]
) -> ProjectRecord:
    """Keep dependencies the workspace owns, once each, never the package itself."""

    packages = []
    for package in project.packages:
        seen: dict[tuple[str, str], Any] = {}
        for spec in package.dependencies:
            key = (spec.target.ecosystem.value, spec.target.name)
            owner = owners.get(key)
            if owner is None or owner == project.repository_id or key in seen:
                continue
            seen[key] = spec
        packages.append(replace(package, dependencies=tuple(seen.values())))
    return replace(project, packages=tuple(packages))


def _owners(
    projects: Iterable[ProjectRecord],
) -> tuple[dict[tuple[str, str], str], set[tuple[str, str]]]:
    owners: dict[tuple[str, str], str] = {}
    ambiguous: set[tuple[str, str]] = set()
    for project in projects:
        for package in project.packages:
            key = (package.key.ecosystem.value, package.key.name)
            if key in owners and owners[key] != project.repository_id:
                ambiguous.add(key)
            owners[key] = project.repository_id
    return {k: v for k, v in owners.items() if k not in ambiguous}, ambiguous


def read_workspace_graph(trees: Sequence[RepoTree]) -> WorkspaceGraph:
    """Read every tree, build the planner's graph over workspace-owned packages."""

    unreadable: dict[str, str] = {}
    projects: list[ProjectRecord] = []
    for tree in trees:
        project = _read_project(tree, unreadable)
        if project is not None:
            projects.append(project)
    owners, ambiguous = _owners(projects)
    for key in sorted(ambiguous):
        unreadable[f"package:{key[0]}:{key[1]}"] = "owned by more than one repository"
    graph = MetadataInventory(
        projects=tuple(_only_workspace(p, owners) for p in projects)
    ).graph()
    by_repo = {t.identifier: t for t in trees}
    versions = {
        pkg.key.value: pkg.version.value
        for proj in graph.projects
        for pkg in proj.packages
    }
    released = _released(by_repo, owners, graph)
    return WorkspaceGraph(
        by_repo,
        graph,
        unreadable,
        released,
        {k: v.removeprefix("repo:") for k, v in owners.items()},
        versions,
    )


def _released(
    trees: Mapping[str, RepoTree],
    owners: Mapping[tuple[str, str], str],
    graph: DependencyGraph,
) -> dict[tuple[str, str], str]:
    """The released version of each workspace package: its repository's newest tag."""

    tags = {
        rid: trees[rid.removeprefix("repo:")].latest_tag()
        for rid in set(owners.values())
    }
    out: dict[tuple[str, str], str] = {}
    for key, rid in owners.items():
        if tags.get(rid):
            out[key] = str(tags[rid])
    return out


# ---------------------------------------------------------------------- closure
def dependents_by_level(wg: WorkspaceGraph, repo: str) -> list[list[str]]:
    """Transitive dependents of ``repo``, dependency-first; level 0 is ``repo``."""

    root = f"repo:{repo}"
    closure = derive_selected_closure(
        wg.graph,
        SelectionPolicy(
            changed_projects=(root,),
            downstream_mode=InclusionMode.TRANSITIVE,
        ),
    )
    return [
        [p.removeprefix("repo:") for p in group] for group in closure.parallel_groups
    ]


# -------------------------------------------------------------------------- plan
@dataclass
class Move:
    """A package version a repository must reach."""

    package: str
    ecosystem: str
    version: str
    source: str  # repository that owns the package
    available: bool  # released, or the trigger itself
    trigger: bool = False


@dataclass
class PlanRow:
    repo: str
    level: int
    action: str = "unaffected"
    moves: list[Move] = field(default_factory=list)
    edits: list[tuple[Reference, str]] = field(default_factory=list)
    locks: list[Reference] = field(default_factory=list)
    version: str | None = None
    new_version: str | None = None
    waits_for: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    release: str = "none"
    published: str | None = None
    bump: bool = True
    skipped_ahead: dict[str, str] | None = None
    packages: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.repo.rsplit("/", 1)[-1]

    @property
    def ready(self) -> bool:
        return not self.waits_for

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "name": self.name,
            "level": self.level,
            "action": self.action,
            "ready": self.ready,
            "waits_for": self.waits_for,
            "release": self.release,
            "published": self.published,
            "bump": self.bump,
            "skipped_ahead": self.skipped_ahead,
            "version": self.version,
            "new_version": self.new_version,
            "moves": [{"package": m.package, "version": m.version} for m in self.moves],
            "references": [
                {**ref.to_dict(), "new_spec": spec} for ref, spec in self.edits
            ]
            + [
                {**ref.to_dict(), "new_spec": f"relock to {self._lock_to(ref)}"}
                for ref in self.locks
            ],
            "problems": self.problems,
        }

    def _lock_to(self, ref: Reference) -> str:
        return next((m.version for m in self.moves if m.package == ref.package), "?")


def carries_shared_pipeline(tree: RepoTree) -> bool:
    """Whether a push of a new version here is tagged and published by the shared pipeline."""

    for rel in tree.files():
        if rel.startswith(".github/workflows/") and rel.endswith((".yml", ".yaml")):
            if "connector_pipeline.yml" in (tree.read(rel) or ""):
                return True
    return False


def release_path(tree: RepoTree, row: PlanRow, local_publish: bool) -> str:
    """How a new version of this repository reaches the index: one path, never two."""

    if row.action not in {"range", "release-only"}:
        return "none"
    if local_publish:
        return "local-publish"
    return "hosted-on-push" if carries_shared_pipeline(tree) else "no-pipeline"


def breaking_policy(tree: RepoTree | None, version: str) -> str:
    """The package's own compatibility promise, else the SemVer default."""

    text = tree.read("pyproject.toml") if tree else None
    if text:
        try:
            declared = (
                (tomllib.loads(text).get("tool") or {}).get("compat") or {}
            ).get("breaking")
        except tomllib.TOMLDecodeError:
            declared = None
        if declared in {"major", "minor"}:
            return str(declared)
    return default_breaking(version)


def scan_tree(tree: RepoTree, names: Mapping[str, set[str]]) -> list[Reference]:
    """Every reference to a sought package in one repository."""

    out: list[Reference] = []
    wanted = [rel for rel in tree.files() if classify(rel) is not None]
    for rel, text in tree.read_many(wanted).items():
        if text:
            out.extend(scan_file(tree.identifier, rel, text, names))
    return out


def sought_names(
    packages: Iterable[tuple[str, str]], images: Iterable[str] = ()
) -> dict[str, set[str]]:
    names: dict[str, set[str]] = {
        PYTHON: set(),
        RUST: set(),
        NODE: set(),
        IMAGE: set(images),
    }
    for eco, name in packages:
        names.setdefault(eco, set()).add(normalize(name))
    return names


def _judge_reference(
    ref: Reference, move: Move, breaking: str, raise_floor: bool
) -> tuple[str, str | None]:
    """``('edit', new)``, ``('lock', None)`` or ``('ok', None)`` for one reference."""

    if ref.pinned:
        behind = parse_version(str(ref.version)) < parse_version(move.version)
        if not behind:
            return "ok", None
        return ("edit", move.version) if ref.kind == "image-tag" else ("lock", None)
    try:
        inside = admits(ref.spec, move.version, ref.ecosystem)
    except ValueError:
        inside = False
    wanted = new_spec(ref.spec, move.version, breaking, ref.ecosystem)
    if not inside or (raise_floor and move.trigger and wanted != ref.spec):
        return "edit", wanted
    return "ok", None


def _record(
    row: PlanRow, ref: Reference, move: Move, breaking: str, raise_floor: bool
) -> None:
    verdict, spec = _judge_reference(ref, move, breaking, raise_floor)
    if verdict == "edit" and spec is not None:
        row.edits.append((ref, spec))
    elif verdict == "lock":
        row.locks.append(ref)
    if verdict != "ok" and move not in row.moves:
        row.moves.append(move)
        if not move.available:
            row.waits_for.append(move.source)


def _plannable(ref: Reference, tree: RepoTree) -> bool:
    """A reference of this repository that is not a requirements file.

    A requirements file is a second list of dependencies: the preparation step
    deletes it, the planner never edits it, and drift still counts it.
    """

    return ref.repo == tree.identifier and ref.kind != "requirements"


def plan_repo(
    tree: RepoTree,
    level: int,
    refs: Sequence[Reference],
    moved: Mapping[tuple[str, str], Move],
    breaking: Mapping[str, str],
    raise_floor: bool,
) -> PlanRow:
    """The cheapest sufficient action for one repository (RM-RELEASE-R011)."""

    row = PlanRow(tree.identifier, level)
    seen: set[tuple[str, str, str, str, str | None]] = set()
    for ref in refs:
        move = moved.get((ref.ecosystem, ref.package))
        if move is None or not _plannable(ref, tree):
            continue
        ident = (ref.file, ref.kind, ref.package, ref.spec, ref.version)
        if ident in seen:  # one edit rewrites every identical occurrence in a file
            continue
        seen.add(ident)
        _record(row, ref, move, breaking[move.package], raise_floor)
    row.waits_for = sorted(set(row.waits_for))
    row.action = "range" if row.edits else "lock-only" if row.locks else "unaffected"
    return row


def _own_moves(
    wg: WorkspaceGraph, repo: str, new_version: str, available: bool = False
) -> dict[tuple[str, str], Move]:
    return {
        key: Move(key[1], key[0], new_version, repo, available=available)
        for key in wg.packages_of(repo)
    }


def _names_to_scan(
    wg: WorkspaceGraph, moved: Mapping[tuple[str, str], Move], members: Sequence[str]
) -> dict[str, set[str]]:
    owned = [k for r in members for k in wg.packages_of(r)]
    return sought_names(
        [(m.ecosystem, m.package) for m in moved.values()] + owned,
        [k[1] for k in owned] + [normalize(r.rsplit("/", 1)[-1]) for r in members],
    )


def _only(rows: list[PlanRow], only: Sequence[str]) -> list[PlanRow]:
    wanted = {o.strip() for o in only if o.strip()}
    return [
        r
        for r in rows
        if not wanted or r.repo.rsplit("/", 1)[-1] in wanted or r.repo in wanted
    ]


def plan_propagation(
    wg: WorkspaceGraph,
    package: str,
    version: str,
    *,
    ecosystem: str = PYTHON,
    raise_floor: bool = False,
    only: Sequence[str] = (),
    local_publish: bool = False,
    published: Mapping[str, Any] | None = None,
    completed: Mapping[str, str] | None = None,
    policy: BumpPolicy = DEFAULT_POLICY,
) -> list[PlanRow]:
    """Dependents of ``package``, transitively, one row each, dependency-first.

    A repository that depends on several moved packages is one row: its edits
    are grouped, so it is changed once per propagation. A dependent that needs
    a source change becomes a moved package itself for the next level, at the
    version its own bump will produce; one that only relocks does not, so the
    cascade stops where ranges already admit the new versions. A repository
    that ``completed`` (its release is confirmed) moves its packages to the
    released version as available, so the next level edits against it.
    """

    key = (ecosystem, normalize(package))
    owner = wg.owners.get(key)
    if owner is None:
        raise ValueError(f"{package} is not a package of any workspace repository")
    moved = {key: Move(key[1], ecosystem, version, owner, True, True)}
    breaking = {key[1]: breaking_policy(wg.trees.get(owner), version)}
    published, completed = published or {}, completed or {}
    levels = dependents_by_level(wg, owner)
    names = _names_to_scan(wg, moved, [r for group in levels[1:] for r in group])
    rows: list[PlanRow] = []
    for level, group in enumerate(levels[1:], 1):
        for repo in group:
            tree = wg.trees[repo]
            row = plan_repo(
                tree, level, scan_tree(tree, names), moved, breaking, raise_floor
            )
            _mark_release_only(wg, row, moved[key], published)
            _complete(wg, row, moved, breaking, tree, published, policy)
            row.release = release_path(tree, row, local_publish)
            _register_released(wg, repo, completed.get(repo), moved, breaking, tree)
            rows.append(row)
    _wait_for_released_dependencies(wg, rows)
    return _only(rows, only)


def _register_released(
    wg: WorkspaceGraph,
    repo: str,
    version: str | None,
    moved: dict[tuple[str, str], Move],
    breaking: dict[str, str],
    tree: RepoTree,
) -> None:
    """A repository whose release is confirmed moves its packages to that version."""

    if version is None:
        return
    for key, move in _own_moves(wg, repo, version, available=True).items():
        moved[key] = move
        breaking[key[1]] = breaking_policy(tree, version)


def _own_keys(wg: WorkspaceGraph, repo: str) -> list[str]:
    return [f"repo:{repo}::{eco}:{name}" for eco, name in wg.packages_of(repo)]


def _wait_for_released_dependencies(wg: WorkspaceGraph, rows: list[PlanRow]) -> None:
    """A dependent relocks against the new release of every workspace dependency it has.

    A dependency that gets a new version in this propagation must be released
    before its dependents can resolve against the moved package: a published
    release of it still carries the old range, and the solver would refuse.
    """

    moving = {r.repo for r in rows if r.action in {"range", "release-only"}}
    for row in rows:
        if row.action == "unaffected":
            continue
        direct = {
            d.removeprefix("repo:")
            for s_, d in wg.graph.project_edges
            if s_ == f"repo:{row.repo}"
        }
        row.waits_for = sorted({*row.waits_for, *(direct & moving)})


def _mark_release_only(
    wg: WorkspaceGraph, row: PlanRow, trigger: Move, published: Mapping[str, Any]
) -> None:
    """A repository whose source is fine but whose published release is behind."""

    if row.action in {"range", "release-only"}:
        return
    for _, name in wg.packages_of(row.repo):
        pub = published.get(name)
        spec = pub.range_of(trigger.package) if pub else None
        if (
            pub is not None
            and spec is not None
            and not admits(spec, trigger.version, trigger.ecosystem)
        ):
            _release_only(row, trigger, pub.version)
            row.problems.append(
                f"published {pub.version} requires {trigger.package}{spec}; main already admits it"
            )
            return
    _mark_unpublished_main(wg, row, trigger, published)


def _release_only(row: PlanRow, trigger: Move, served: str | None) -> None:
    row.action = "release-only"
    row.published = served
    row.moves.append(trigger)


def _mark_unpublished_main(
    wg: WorkspaceGraph, row: PlanRow, trigger: Move, published: Mapping[str, Any]
) -> None:
    """Main declares a version the index does not serve (or never served at all)."""

    own = [wg.versions.get(k) for k in _own_keys(wg, row.repo)]
    main = next((v for v in own if v), None)
    served = _served_version(wg, row.repo, published)
    if (
        main is None or not published
    ):  # no version to release, or the index was not read
        return
    if served is None or parse_version(main) > parse_version(served):
        _release_only(row, trigger, served)
        row.problems.append(
            f"main declares {main} but the index serves {served or 'nothing'}: release it"
        )


def _served_version(
    wg: WorkspaceGraph, repo: str, published: Mapping[str, Any]
) -> str | None:
    return next(
        (published[n].version for _, n in wg.packages_of(repo) if n in published),
        None,
    )


def _served_info(wg: WorkspaceGraph, repo: str, published: Mapping[str, Any]) -> Any:
    return next((published[n] for _, n in wg.packages_of(repo) if n in published), None)


def _python_names(wg: WorkspaceGraph, repo: str) -> list[str]:
    return [n for e, n in wg.packages_of(repo) if e == PYTHON]


def _floor(row: PlanRow, tree: RepoTree, pub: Any) -> tuple[str, str]:
    """The highest of main, the highest tag and the highest release the index serves."""

    seen = {"index": pub.top if pub else None, "tag": tree.latest_tag()}
    assert row.version is not None
    return max(
        [("main", row.version), *((k, v) for k, v in seen.items() if v)],
        key=lambda item: parse_version(item[1]),
    )


def _decide_bump(row: PlanRow, tree: RepoTree, pub: Any, policy: BumpPolicy) -> None:
    """The next version, above main, the highest tag and everything the index serves.

    Main already above all of them and not yet served is released as it is.
    Otherwise the bump starts from the highest of the three, by the ordinary
    part, or by the ahead part when that highest is not main (the row then says
    so); a number the index ever served, yanked ones included, is never reused.
    """

    source, floor = _floor(row, tree, pub)
    taken = pub.numbers if pub else frozenset()
    row.new_version = _next_number(row, source, floor, taken, policy)
    row.bump = row.new_version != row.version
    row.skipped_ahead = _skipped(str(row.version), source, floor)


def _next_number(
    row: PlanRow, source: str, floor: str, taken: frozenset[str], policy: BumpPolicy
) -> str:
    """Main's own version when it is released as it is, else the next free number."""

    if row.action == "release-only" and source == "main" and row.version not in taken:
        return str(row.version)
    return _free_number(
        floor, policy.ahead if source != "main" else policy.ordinary, taken
    )


def _free_number(floor: str, part: str, taken: frozenset[str]) -> str:
    """The next number above ``floor`` by ``part`` that the index never served."""

    candidate = bump_part(floor, part)
    while candidate in taken:
        candidate = bump_part(candidate, part)
    return candidate


def _skipped(main: str, source: str, floor: str) -> dict[str, str] | None:
    if source == "main":
        return None
    return {
        "above": source,
        "floor": floor,
        "main": main,
        "reason": f"the {source} has {floor}, main has {main}",
    }


def _complete(
    wg: WorkspaceGraph,
    row: PlanRow,
    moved: dict[tuple[str, str], Move],
    breaking: dict[str, str],
    tree: RepoTree,
    published: Mapping[str, Any],
    policy: BumpPolicy,
) -> None:
    """Predict the repository's own next version and register what it moves."""

    row.packages = _python_names(wg, row.repo)
    declared = [wg.versions.get(k) for k in _own_keys(wg, row.repo)]
    row.version = next((v for v in declared if v), None)
    if row.action not in {"range", "release-only"}:
        return
    if row.version is None:
        row.problems.append("no declared version to bump from")
        return
    row.published = row.published or _served_version(wg, row.repo, published)
    _decide_bump(row, tree, _served_info(wg, row.repo, published), policy)
    assert row.new_version is not None
    for key, move in _own_moves(wg, row.repo, row.new_version).items():
        moved[key] = move
        breaking[key[1]] = breaking_policy(tree, row.new_version)
