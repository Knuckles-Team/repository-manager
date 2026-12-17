"""Versions, ranges and references for dependency propagation (RM-RELEASE-R011, R013, R014).

Pure functions, no process calls. Three concerns live here because the rollout
engine and the drift report share them:

* **versions and the range policy** -- a range follows the dependency's
  compatibility contract (``>=<tested floor>,<<next breaking version>``), not
  its minor;
* **references** -- every place the workspace names a package with a version:
  ``pyproject.toml``, lock files, requirements and constraints files,
  Dockerfiles, workflow pins, image tags in deployment manifests, ``Cargo``
  and ``npm`` manifests and locks;
* **drift** -- the references that are behind the released version.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

PYTHON, RUST, NODE, IMAGE = "python", "rust", "node", "image"
PIN_KINDS = frozenset({"lock", "cargo-lock", "npm-lock", "image-tag"})
SKIPPED_SEGMENTS = frozenset(
    {"tests", "test", "fixtures", "node_modules", ".venv", "build", "docs", "vendor"}
)
MAX_FILE_BYTES = 8 * 1024 * 1024


# ----------------------------------------------------------------------- versions
def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_version(text: str) -> tuple[int, ...]:
    return tuple(int(p) for p in re.findall(r"\d+", text)[:3]) or (0,)


BUMP_PARTS = ("patch", "minor", "major")


@dataclass(frozen=True)
class BumpPolicy:
    """Which part a row's bump raises: ordinary rows, and rows that skipped ahead."""

    ordinary: str = "patch"
    ahead: str = "minor"

    def __post_init__(self) -> None:
        for part in (self.ordinary, self.ahead):
            if part not in BUMP_PARTS:
                raise ValueError(
                    f"a bump is one of {', '.join(BUMP_PARTS)}, not {part!r}"
                )


DEFAULT_POLICY = BumpPolicy()


def bump_part(version: str, part: str) -> str:
    """The next ``MAJOR.MINOR.PATCH`` above ``version`` by ``part``."""

    if part not in BUMP_PARTS:
        raise ValueError(f"a bump is one of {', '.join(BUMP_PARTS)}, not {part!r}")
    numbers = [int(x) for x in re.findall(r"\d+", version)[:3]]
    if len(numbers) != 3:
        raise ValueError(f"{version!r} is not MAJOR.MINOR.PATCH")
    major, minor, patch = numbers
    return {
        "major": f"{major + 1}.0.0",
        "minor": f"{major}.{minor + 1}.0",
        "patch": f"{major}.{minor}.{patch + 1}",
    }[part]


def default_breaking(version: str) -> str:
    """SemVer: below 1.0 every minor may break, from 1.0 only a major does."""

    return "major" if parse_version(version)[0] >= 1 else "minor"


def next_breaking(version: str, breaking: str) -> str:
    major, minor, *_ = (*parse_version(version), 0, 0)
    if breaking == "major":
        return str(major + 1)
    if breaking == "minor":
        return f"{major}.{minor + 1}"
    raise ValueError(f"breaking must be 'major' or 'minor', got {breaking!r}")


_JOIN = {RUST: ", "}


def contract_range(floor: str, breaking: str, ecosystem: str = PYTHON) -> str:
    """``>=<tested floor>,<<next breaking version>`` for the ecosystem's syntax."""

    ceiling = next_breaking(floor, breaking)
    if ecosystem == NODE:
        padded = ".".join((ceiling.split(".") + ["0", "0"])[:3])
        return f">={floor} <{padded}"
    return f">={floor}{_JOIN.get(ecosystem, ',')}<{ceiling}"


def _python_admits(spec: str, version: str) -> bool:
    try:
        return SpecifierSet(spec).contains(Version(version), prereleases=True)
    except (InvalidSpecifier, InvalidVersion) as exc:
        raise ValueError(f"unreadable requirement {spec!r}: {exc}") from exc


_CLAUSE = re.compile(
    r"^(?P<op>\^|~>|~=|~|>=|<=|>|<|=)?\s*v?(?P<ver>[0-9][0-9A-Za-z.*xX+-]*)$"
)


def _caret_ceiling(nums: list[int]) -> tuple[int, int, int]:
    major, minor, patch = (nums + [0, 0, 0])[:3]
    if major or len(nums) == 1:
        return (major + 1, 0, 0)
    if minor or len(nums) == 2:
        return (0, minor + 1, 0)
    return (0, 0, patch + 1)


def _clause_numbers(raw: list[str]) -> list[int]:
    leading = [re.match(r"\d+", p) for p in raw]
    return [int(m.group(0)) for m in leading if m] or [0]


def _wildcard_cut(raw: list[str], op: str) -> tuple[list[str], str]:
    """``1.2.x`` means ``~1.2``; a bare ``x`` means any version."""

    stop = next((i for i, p in enumerate(raw) if p in {"x", "X", "*"}), None)
    if stop is None:
        return raw, op
    raw = raw[:stop]
    return raw, "~" if raw else ">="


def _tilde_ceiling(nums: list[int]) -> tuple[int, int, int]:
    return (nums[0], nums[1] + 1, 0) if len(nums) > 1 else (nums[0] + 1, 0, 0)


def _clause_admits(clause: str, version: tuple[int, ...], default_op: str) -> bool:
    m = _CLAUSE.fullmatch(clause.strip())
    if not m:
        raise ValueError(f"unreadable requirement {clause!r}")
    raw, op = _wildcard_cut(m.group("ver").split("."), m.group("op") or default_op)
    nums = _clause_numbers(raw)
    padded = tuple((nums + [0, 0, 0])[:3])
    v = (version + (0, 0, 0))[:3]
    if op == "^":
        return padded <= v < _caret_ceiling(nums)
    if op in {"~", "~>"}:
        return padded <= v < _tilde_ceiling(nums)
    return {
        "=": v == padded,
        ">=": v >= padded,
        ">": v > padded,
        "<=": v <= padded,
        "<": v < padded,
    }[op]


def _semver_admits(spec: str, version: str, default_op: str) -> bool:
    if not spec.strip() or spec.strip() in {"*", "latest"}:
        return True
    parsed = parse_version(version)
    clauses = [c for c in re.split(r",|\s+(?=[<>=^~])", spec.strip()) if c.strip()]
    return all(_clause_admits(c, parsed, default_op) for c in clauses)


def admits(spec: str, version: str, ecosystem: str = PYTHON) -> bool:
    """Whether a requirement ``spec`` admits ``version`` (empty spec admits all)."""

    if ecosystem == RUST:
        return _semver_admits(spec, version, "^")
    if ecosystem == NODE:
        return _semver_admits(spec, version, "=")
    return _python_admits(spec, version) if spec.strip() else True


def new_spec(old: str, version: str, breaking: str, ecosystem: str = PYTHON) -> str:
    """The replacement for a reference that must move to ``version``."""

    exact = _exact(old.strip(), ecosystem)
    if exact is not None:
        return exact.format(version=version)
    return contract_range(version, breaking, ecosystem)


def _exact(old: str, ecosystem: str) -> str | None:
    """The shape of an exact pin in the ecosystem's own syntax, or ``None`` for a range."""

    if ecosystem == PYTHON:
        return "=={version}" if old.startswith("==") else None
    if ecosystem == RUST:
        return "={version}" if old.startswith("=") else None
    return "{version}" if old[:1].isdigit() else None


# --------------------------------------------------------------------- references
@dataclass(frozen=True)
class Reference:
    """One place a repository names a package and (usually) a version."""

    repo: str
    file: str
    line: int
    kind: str
    ecosystem: str
    package: str
    spec: str = ""
    version: str | None = None

    @property
    def pinned(self) -> bool:
        return self.kind in PIN_KINDS

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "line": self.line,
            "kind": self.kind,
            "package": self.package,
            "spec": self.spec if not self.pinned else None,
            "version": self.version,
        }


_QUOTED_REQ = re.compile(
    r"""(?P<q>["'])(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?P<extras>\[[^\]]*\])?"""
    r"""(?P<spec>\s*[<>=!~](?:(?!(?P=q))[^;])*)?(?P<marker>;(?:(?!(?P=q)).)*)?(?P=q)"""
)
_LINE_REQ = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?P<extras>\[[^\]]*\])?\s*"
    r"(?P<spec>(?:==|>=|<=|~=|!=|<|>)[^;#\s]*(?:\s*,\s*(?:==|>=|<=|~=|!=|<|>)[^;#\s]*)*)?"
)
_TOKEN_REQ = re.compile(
    r"""(?<![\w./=-])(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?P<extras>\[[^\]\s]*\])?"""
    r"""(?P<spec>(?:==|>=|<=|~=|!=|<|>)[^\s"'\\;|&]+)"""
)
_IMAGE_REF = re.compile(
    r"""(?:image:\s*|FROM\s+(?:--\S+\s+)?)["']?(?P<img>[^\s"':@]+(?::\d+)?[^\s"':@]*)"""
    r""":(?P<tag>v?\d+\.\d+\.\d+)(?:@sha256:[0-9a-f]{64})?"""
)


_UV_REQUIREMENT_KEYS = (
    "override-dependencies",
    "constraint-dependencies",
    "dev-dependencies",
)


def _groups(table: Mapping[str, Any] | None) -> list[Any]:
    return [item for group in (table or {}).values() for item in group or []]


def requirement_strings(pyproject: Mapping[str, Any]) -> set[str]:
    """Every requirement string a ``pyproject.toml`` declares, wherever it sits."""

    project = pyproject.get("project") or {}
    uv = (pyproject.get("tool") or {}).get("uv") or {}
    found: list[Any] = [
        *(project.get("dependencies") or []),
        *_groups(project.get("optional-dependencies")),
        *_groups(pyproject.get("dependency-groups")),
        *((pyproject.get("build-system") or {}).get("requires") or []),
        *_groups({k: uv.get(k) for k in _UV_REQUIREMENT_KEYS}),
    ]
    return {r for r in found if isinstance(r, str)}


def _line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _pyproject_refs(repo: str, rel: str, text: str, names: set[str]) -> list[Reference]:
    try:
        known = requirement_strings(tomllib.loads(text))
    except tomllib.TOMLDecodeError:
        return []
    out = []
    for m in _QUOTED_REQ.finditer(text):
        if normalize(m.group("name")) not in names or m.group(0)[1:-1] not in known:
            continue
        spec = (m.group("spec") or "").strip()
        out.append(
            Reference(
                repo,
                rel,
                _line_of(text, m.start()),
                "pyproject",
                PYTHON,
                normalize(m.group("name")),
                spec,
            )
        )
    return out


def _lock_refs(repo: str, rel: str, text: str, names: set[str]) -> list[Reference]:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return []
    out = []
    for pkg in data.get("package", []) or []:
        name = normalize(str(pkg.get("name", "")))
        source = pkg.get("source") or {}
        if name in names and not (source.get("editable") or source.get("virtual")):
            out.append(
                Reference(
                    repo, rel, 0, "lock", PYTHON, name, "", str(pkg.get("version"))
                )
            )
    return out


def _requirements_refs(
    repo: str, rel: str, text: str, names: set[str]
) -> list[Reference]:
    out = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        m = _LINE_REQ.match(line) if line and not line.startswith("-") else None
        if m and normalize(m.group("name")) in names:
            out.append(
                Reference(
                    repo,
                    rel,
                    number,
                    "requirements",
                    PYTHON,
                    normalize(m.group("name")),
                    (m.group("spec") or "").strip(),
                )
            )
    return out


def _token_refs(
    repo: str, rel: str, text: str, names: set[str], kind: str
) -> list[Reference]:
    out = []
    for m in _TOKEN_REQ.finditer(text):
        if normalize(m.group("name")) in names:
            out.append(
                Reference(
                    repo,
                    rel,
                    _line_of(text, m.start()),
                    kind,
                    PYTHON,
                    normalize(m.group("name")),
                    m.group("spec").strip(),
                )
            )
    return out


def _image_refs(repo: str, rel: str, text: str, names: set[str]) -> list[Reference]:
    out = []
    for m in _IMAGE_REF.finditer(text):
        name = normalize(m.group("img").rsplit("/", 1)[-1])
        if name in names:
            out.append(
                Reference(
                    repo,
                    rel,
                    _line_of(text, m.start()),
                    "image-tag",
                    IMAGE,
                    name,
                    "",
                    m.group("tag").lstrip("v"),
                )
            )
    return out


_CARGO_SECTIONS = ("dependencies", "dev-dependencies", "build-dependencies")


def _cargo_version(value: Any) -> str | None:
    spec = value if isinstance(value, str) else (value or {}).get("version")
    return spec if isinstance(spec, str) else None


def _cargo_specs(data: Mapping[str, Any]) -> Iterable[tuple[str, str]]:
    tables = [data, data.get("workspace") or {}, *(data.get("target") or {}).values()]
    for table in tables:
        for section in _CARGO_SECTIONS:
            for name, value in (table.get(section) or {}).items():
                spec = _cargo_version(value)
                if spec is not None:
                    yield name, spec


def _cargo_refs(repo: str, rel: str, text: str, names: set[str]) -> list[Reference]:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return []
    return [
        Reference(repo, rel, 0, "cargo", RUST, normalize(name), spec)
        for name, spec in _cargo_specs(data)
        if normalize(name) in names
    ]


def _cargo_lock_refs(
    repo: str, rel: str, text: str, names: set[str]
) -> list[Reference]:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return []
    return [
        Reference(
            repo,
            rel,
            0,
            "cargo-lock",
            RUST,
            normalize(str(p["name"])),
            "",
            str(p["version"]),
        )
        for p in data.get("package", []) or []
        if p.get("source") and normalize(str(p.get("name", ""))) in names
    ]


def _npm_refs(repo: str, rel: str, text: str, names: set[str]) -> list[Reference]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []
    out = []
    for section in (
        "dependencies",
        "devDependencies",
        "peerDependencies",
        "optionalDependencies",
    ):
        for name, spec in (data.get(section) or {}).items():
            if normalize(name) in names and isinstance(spec, str):
                out.append(Reference(repo, rel, 0, "npm", NODE, normalize(name), spec))
    return out


def _npm_lock_refs(repo: str, rel: str, text: str, names: set[str]) -> list[Reference]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []
    out = []
    for key, value in (data.get("packages") or {}).items():
        name = (
            normalize(key.rsplit("node_modules/", 1)[-1])
            if "node_modules/" in key
            else ""
        )
        if name in names and isinstance(value, dict) and value.get("version"):
            out.append(
                Reference(
                    repo, rel, 0, "npm-lock", NODE, name, "", str(value["version"])
                )
            )
    return out


def classify(rel: str) -> str | None:
    """The reference kind a tracked file can hold, or ``None`` to skip it."""

    parts = rel.split("/")
    if SKIPPED_SEGMENTS & set(parts[:-1]):
        return None
    base = parts[-1]
    simple = {
        "pyproject.toml": "pyproject",
        "uv.lock": "lock",
        "Cargo.toml": "cargo",
        "Cargo.lock": "cargo-lock",
        "package.json": "npm",
        "package-lock.json": "npm-lock",
    }
    if base in simple:
        return simple[base]
    if re.fullmatch(r"(requirements|constraints)[\w.-]*\.txt", base):
        return "requirements"
    if base.startswith("Dockerfile") or base.endswith(".dockerfile"):
        return "dockerfile"
    if base.endswith((".yml", ".yaml")):
        return "workflow" if rel.startswith(".github/workflows/") else "manifest"
    return None


_SCANNERS = {
    "pyproject": _pyproject_refs,
    "lock": _lock_refs,
    "requirements": _requirements_refs,
    "cargo": _cargo_refs,
    "cargo-lock": _cargo_lock_refs,
    "npm": _npm_refs,
    "npm-lock": _npm_lock_refs,
}


def scan_file(
    repo: str, rel: str, text: str, names: Mapping[str, set[str]]
) -> list[Reference]:
    """References in one file; ``names`` maps an ecosystem to the packages sought."""

    kind = classify(rel)
    if kind in _SCANNERS:
        eco = {"cargo": RUST, "cargo-lock": RUST, "npm": NODE, "npm-lock": NODE}.get(
            kind, PYTHON
        )
        return _SCANNERS[kind](repo, rel, text, names.get(eco, set()))
    out: list[Reference] = []
    if kind in {"dockerfile", "workflow"}:
        out.extend(_token_refs(repo, rel, text, names.get(PYTHON, set()), kind))
    if kind in {"dockerfile", "manifest"}:
        out.extend(_image_refs(repo, rel, text, names.get(IMAGE, set())))
    return out


# --------------------------------------------------------------------------- edits
def _sub_quoted(text: str, package: str, old: str, new: str, known: set[str]) -> str:
    def sub(m: re.Match[str]) -> str:
        if normalize(m.group("name")) != package or m.group(0)[1:-1] not in known:
            return m.group(0)
        if (m.group("spec") or "").strip() != old:
            return m.group(0)
        return f"{m.group('q')}{m.group('name')}{m.group('extras') or ''}{new}{m.group('marker') or ''}{m.group('q')}"

    return _QUOTED_REQ.sub(sub, text)


def _sub_tokens(text: str, package: str, old: str, new: str) -> str:
    def sub(m: re.Match[str]) -> str:
        same = normalize(m.group("name")) == package and m.group("spec").strip() == old
        return (
            f"{m.group('name')}{m.group('extras') or ''}{new}" if same else m.group(0)
        )

    return _TOKEN_REQ.sub(sub, text)


def _sub_lines(text: str, package: str, old: str, new: str) -> str:
    out = []
    for raw in text.splitlines(keepends=True):
        body = raw.split("#", 1)[0].strip()
        m = _LINE_REQ.match(body) if body and not body.startswith("-") else None
        if (
            m
            and normalize(m.group("name")) == package
            and (m.group("spec") or "").strip() == old
        ):
            start = raw.index(m.group("name"))
            end = start + len(m.group(0))
            raw = (
                raw[:start]
                + f"{m.group('name')}{m.group('extras') or ''}{new}"
                + raw[end:]
            )
        out.append(raw)
    return "".join(out)


def _sub_manifest_value(text: str, package: str, old: str, new: str, kind: str) -> str:
    key = r"[\w.@/-]+"
    if kind == "cargo":
        pattern = rf'^(?P<k>\s*(?P<n>{key})\s*=\s*)"(?P<v>[^"]*)"|(?P<k2>\bversion\s*=\s*)"(?P<v2>[^"]*)"'
    else:
        pattern = rf'(?P<k>"(?P<n>{key})"\s*:\s*)"(?P<v>[^"]*)"'

    def sub(m: re.Match[str]) -> str:
        if kind == "cargo" and m.group("k2"):
            return m.group(0)
        if normalize(m.group("n") or "") != package or m.group("v") != old:
            return m.group(0)
        return f'{m.group("k")}"{new}"'

    return re.sub(pattern, sub, text, flags=re.M)


def _sub_cargo_inline(text: str, package: str, old: str, new: str) -> str:
    pattern = rf'(?P<head>^\s*{re.escape(package)}\s*=\s*\{{[^}}]*version\s*=\s*)"(?P<v>[^"]*)"'
    return re.sub(
        pattern,
        lambda m: f'{m.group("head")}"{new}"' if m.group("v") == old else m.group(0),
        text,
        flags=re.M | re.I,
    )


def _sub_image(text: str, package: str, old: str, new: str) -> str:
    def sub(m: re.Match[str]) -> str:
        same = normalize(m.group("img").rsplit("/", 1)[-1]) == package
        if not same or m.group("tag").lstrip("v") != old:
            return m.group(0)
        prefix = "v" if m.group("tag").startswith("v") else ""
        return m.group(0).replace(f":{m.group('tag')}", f":{prefix}{new}", 1)

    return _IMAGE_REF.sub(sub, text)


def edit_reference(rel: str, text: str, ref: Reference, new: str) -> str:
    """Rewrite ``ref`` in the file text; the result equals ``text`` when nothing matched."""

    old = ref.spec if ref.kind != "image-tag" else str(ref.version)
    if ref.kind == "pyproject":
        known = requirement_strings(tomllib.loads(text))
        return _sub_quoted(text, ref.package, old, new, known)
    if ref.kind == "requirements":
        return _sub_lines(text, ref.package, old, new)
    if ref.kind in {"dockerfile", "workflow"}:
        return _sub_tokens(text, ref.package, old, new)
    if ref.kind == "image-tag":
        return _sub_image(text, ref.package, old, new)
    if ref.kind in {"cargo", "npm"}:
        out = _sub_manifest_value(text, ref.package, old, new, ref.kind)
        return (
            _sub_cargo_inline(out, ref.package, old, new)
            if ref.kind == "cargo"
            else out
        )
    return text


# ------------------------------------------------------------------------- drift
@dataclass(frozen=True)
class Drift:
    reference: Reference
    released: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo": self.reference.repo,
            **self.reference.to_dict(),
            "released": self.released,
            "reason": self.reason,
        }


def drift_of(ref: Reference, released: str) -> Drift | None:
    """Why ``ref`` is behind ``released``, or ``None`` when it is not."""

    if ref.pinned:
        if parse_version(str(ref.version)) < parse_version(released):
            return Drift(ref, released, f"{ref.kind} pins {ref.version}")
        return None
    try:
        if not admits(ref.spec, released, ref.ecosystem):
            return Drift(ref, released, f"range {ref.spec} excludes it")
    except ValueError as exc:
        return Drift(ref, released, str(exc))
    return None
