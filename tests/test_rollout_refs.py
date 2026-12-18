"""RM-RELEASE-R013, R014: ranges by contract and the reference census (pure functions)."""

from __future__ import annotations

import pytest

from repository_manager.rollout_graph import breaking_policy
from repository_manager.rollout_refs import (
    admits,
    contract_range,
    default_breaking,
    drift_of,
    edit_reference,
    new_spec,
    next_breaking,
    scan_file,
)


class Tree:
    def __init__(self, text: str) -> None:
        self.text = text

    def read(self, rel: str) -> str:
        return self.text


# spec: RM-RELEASE-R013
def test_contract_range_follows_the_declared_promise_or_the_semver_default() -> None:
    assert (
        default_breaking("0.17.1") == "minor" and default_breaking("1.2.0") == "major"
    )
    assert contract_range("0.17.1", default_breaking("0.17.1")) == ">=0.17.1,<0.18"
    assert contract_range("1.2.0", default_breaking("1.2.0")) == ">=1.2.0,<2"
    assert next_breaking("0.17.1", "major") == "1"
    with pytest.raises(ValueError, match="major"):
        next_breaking("1.0.0", "calendar")
    declared = Tree('[tool.compat]\nbreaking = "major"\n')
    assert breaking_policy(declared, "0.17.1") == "major"  # type: ignore[arg-type]
    assert breaking_policy(Tree("[project]\nname='x'\n"), "0.17.1") == "minor"  # type: ignore[arg-type]
    assert breaking_policy(None, "2.0.0") == "major"


# spec: RM-RELEASE-R013
def test_admits_reads_python_cargo_and_npm_ranges() -> None:
    assert not admits(">=0.11,<0.12", "0.17.1") and admits(">=0.17.1,<0.18", "0.17.9")
    assert admits("", "9.9.9")
    assert admits("0.5", "0.5.9", "rust") and not admits("0.5", "0.6.0", "rust")
    assert admits("^1.2.3", "1.9.0", "node") and not admits("^1.2.3", "2.0.0", "node")
    assert admits("1.0.0", "1.0.0", "node") and not admits("1.0.0", "1.0.1", "node")
    with pytest.raises(ValueError, match="unreadable"):
        admits("not a range", "1.0.0")


# spec: RM-RELEASE-R013
def test_an_exact_pin_stays_exact() -> None:
    assert new_spec("==0.14.0", "0.17.1", "minor") == "==0.17.1"
    assert new_spec(">=0.11,<0.12", "0.17.1", "minor") == ">=0.17.1,<0.18"


FILES = {
    "pyproject.toml": (
        '[project]\nname = "x"\ndependencies = ["lib[mcp]>=1.0,<1.1; python_version > \'3.9\'"]\n',
        "pyproject",
    ),
    "requirements.txt": ("lib>=1.0,<1.1  # pinned\nother==2\n", "requirements"),
    "Dockerfile": ("RUN pip install 'lib==1.0.0' other\n", "dockerfile"),
    ".github/workflows/ci.yml": (
        "steps:\n  - run: pip install lib>=1.0,<1.1\n",
        "workflow",
    ),
    "Cargo.toml": ('[package]\nname = "x"\n[dependencies]\nlib = "=1.0.0"\n', "cargo"),
    "package.json": ('{"dependencies": {"lib": "1.0.0"}}\n', "npm"),
    "stack.yml": (
        "services:\n  a:\n    image: reg.example.org/t/lib:1.0.0\n",
        "image-tag",
    ),
}


@pytest.mark.parametrize("rel", sorted(FILES))
# spec: RM-RELEASE-R014
def test_each_reference_kind_is_found_and_rewritten(rel: str) -> None:
    text, kind = FILES[rel]
    names = {"python": {"lib"}, "rust": {"lib"}, "node": {"lib"}, "image": {"lib"}}
    refs = [r for r in scan_file("r", rel, text, names) if r.kind == kind]
    assert refs, rel
    ref = refs[0]
    new = (
        ref.version
        and "1.2.0"
        or (">=1.2.0,<2" if ref.kind not in {"cargo", "npm"} else "=1.2.0")
    )
    if ref.kind == "dockerfile":
        new = "==1.2.0"
    if ref.kind == "npm":
        new = "1.2.0"
    out = edit_reference(rel, text, ref, new)
    assert out != text and new in out
    assert not drift_of(refs[0], "1.0.0")  # at 1.0.0 nothing is behind
    assert drift_of(refs[0], "1.2.0") is not None or kind == "pyproject"


def test_lock_files_are_pinned_references_and_own_package_is_not_one() -> None:
    lock = 'version = 1\n[[package]]\nname = "x"\nversion = "1.0.0"\nsource = { editable = "." }\n[[package]]\nname = "lib"\nversion = "1.0.0"\n'
    refs = scan_file("r", "uv.lock", lock, {"python": {"lib", "x"}})
    assert [(r.package, r.version) for r in refs] == [("lib", "1.0.0")]
    assert drift_of(refs[0], "1.2.0").reason == "lock pins 1.0.0"  # type: ignore[union-attr]
