"""RM-CONNECTOR-R006: the package-wide retired-name scan.

The row removes the dead adapters, duplicate publishers and fallback imports
that supported the old connector path. Its bound test names
``tests/governance/test_no_parallel_lane_authority.py``'s parametrized scan;
this module extends that scan beyond governance: every production file under
``repository_manager/`` -- ``repository_manager/governance/`` included -- is
scanned for the retired package name.

The retired names are not retyped here: they are imported from the governance
scan module that owns them. The hit rule is broader than that module's
exact-match helper on purpose: ``RM-CONNECTOR-R003`` retires
``scion_sdk.governance.lanes`` *and its package*, and this row names the
retired *package* name, so any import of ``scion_sdk.governance`` or anything
under it is a hit. The scan is AST-import-based, not a text scan: prose that
names the retired path (merge_queue's history notes, the governance package
docstring) is not an import and must not fail the clean tree.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests.governance.test_no_parallel_lane_authority import (
    RETIRED_LANE_MODULE,
    RETIRED_LANE_PACKAGE,
)

PRODUCTION_ROOT = Path(__file__).resolve().parents[1] / "repository_manager"


def _production_files() -> list[Path]:
    """Every production file -- the whole package, governance included."""
    return sorted(
        path
        for path in PRODUCTION_ROOT.rglob("*.py")
        if "__pycache__" not in path.parts
    )


def _retired_module_hit(module: str) -> str | None:
    """The retired package name a dotted module path carries, if any."""
    if module == RETIRED_LANE_PACKAGE or module.startswith(RETIRED_LANE_PACKAGE + "."):
        return module
    return None


def _retired_import_hit(tree: ast.Module) -> str | None:
    """The first import in the tree that names the retired package."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                hit = _retired_module_hit(alias.name)
                if hit is not None:
                    return f"import {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            hit = _retired_module_hit(node.module)
            if hit is not None:
                return f"from {node.module} import ..."
    return None


def _scan_findings(files: list[Path]) -> list[str]:
    """One finding per production file that still imports the retired name."""
    findings: list[str] = []
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        hit = _retired_import_hit(tree)
        if hit is not None:
            findings.append(f"{path}: still imports the retired package ({hit})")
    return findings


# spec: RM-CONNECTOR-R006
def test_no_retired_package_name_in_production_code() -> None:
    files = _production_files()
    assert files, "the production package is not discoverable"
    assert any("governance" in path.parts for path in files), (
        "the scan must extend beyond governance into repository_manager/governance/"
    )
    findings = _scan_findings(files)
    assert findings == [], "\n".join(findings)


def test_the_retired_names_are_the_governance_scan_names() -> None:
    assert RETIRED_LANE_MODULE.startswith(RETIRED_LANE_PACKAGE + ".")
    assert _retired_module_hit(RETIRED_LANE_PACKAGE) == RETIRED_LANE_PACKAGE
    assert _retired_module_hit(RETIRED_LANE_MODULE) == RETIRED_LANE_MODULE
    assert _retired_module_hit("scion_sdk.mcp") is None


def test_fixture_with_a_retired_import_is_caught(tmp_path: Path) -> None:
    path = tmp_path / "old_adapter.py"
    path.write_text(
        "from scion_sdk.governance.lanes import LaneRegistry\n", encoding="utf-8"
    )
    findings = _scan_findings([path])
    assert len(findings) == 1, findings
    assert "still imports the retired package" in findings[0]
    assert RETIRED_LANE_MODULE in findings[0]


def test_fixture_with_a_bare_retired_package_import_is_caught(tmp_path: Path) -> None:
    path = tmp_path / "fallback.py"
    path.write_text("import scion_sdk.governance\n", encoding="utf-8")
    findings = _scan_findings([path])
    assert len(findings) == 1, findings
    assert RETIRED_LANE_PACKAGE in findings[0]


def test_fixture_where_a_retired_name_is_only_prose_is_not_caught(tmp_path: Path) -> None:
    path = tmp_path / "history_note.py"
    path.write_text(
        '"""Historical note: the old path reached scion_sdk.governance.lanes."""\n'
        "import json\n",
        encoding="utf-8",
    )
    findings = _scan_findings([path])
    assert findings == [], findings
