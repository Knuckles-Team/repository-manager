"""RM-CONNECTOR-R002: proofs for the orchestration import inventory gate.

The row (``specs/connector-boundary/requirements.md``) inventories every
production and test import drawn from the orchestration package and
classifies each as orchestration, connector transport, governance or obsolete;
a dynamic import (``importlib.import_module``) with a non-literal name is a
failure, not a class. Today no import from the orchestration package exists in
the code, so the committed inventory is empty and the bound test asserts that
while the fixture trees below prove the gate fails the ways the row names.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "scripts" / "check_import_inventory.py"
INVENTORY = ROOT / "scripts" / "import_inventory.json"


def _load_gate() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_import_inventory_bound", GATE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


gate = _load_gate()


def _fixture_root(tmp_path: Path) -> Path:
    root = tmp_path / "tree"
    (root / "repository_manager").mkdir(parents=True)
    (root / "tests").mkdir()
    return root


def _plant(root: Path, text: str, name: str = "repository_manager/consumer.py") -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_inventory(root: Path, records: list[dict]) -> Path:
    path = root / "inventory.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def _check(root: Path, inventory: Path) -> list[str]:
    return gate.check_tree(root, inventory)


# spec: RM-CONNECTOR-R002
def test_every_orchestration_import_has_one_disposition_and_none_is_dynamic() -> None:
    findings = _check(ROOT, INVENTORY)
    assert findings == [], "\n".join(findings)
    assert json.loads(INVENTORY.read_text(encoding="utf-8")) == [], (
        "RM-CONNECTOR-R002: today no import from the orchestration package "
        "exists in the code, so the committed inventory is empty"
    )


def test_fixture_with_an_unclassified_import_fails_with_the_finding_named(
    tmp_path: Path,
) -> None:
    root = _fixture_root(tmp_path)
    _plant(root, "from agent_orchestration.graph import run_graph\n")
    findings = _check(root, _write_inventory(root, []))
    assert len(findings) == 1, findings
    assert "unclassified orchestration import" in findings[0]
    assert "agent_orchestration.graph" in findings[0]
    assert "run_graph" in findings[0]
    assert "repository_manager/consumer.py:1" in findings[0]


def test_fixture_with_a_non_literal_dynamic_import_fails_with_the_finding_named(
    tmp_path: Path,
) -> None:
    root = _fixture_root(tmp_path)
    _plant(
        root,
        "import importlib\n"
        "\n"
        "import agent_orchestration.graph\n"
        "\n"
        "\n"
        "def load(name):\n"
        "    return importlib.import_module(name)\n",
    )
    records = [
        {
            "module": "agent_orchestration.graph",
            "symbol": "agent_orchestration",
            "caller": "repository_manager/consumer.py",
            "class": "orchestration",
        }
    ]
    findings = _check(root, _write_inventory(root, records))
    assert len(findings) == 1, findings
    assert "non-literal dynamic import" in findings[0]
    assert "repository_manager/consumer.py:7" in findings[0]


def test_fixture_with_a_classified_import_passes(tmp_path: Path) -> None:
    root = _fixture_root(tmp_path)
    _plant(root, "from agent_utilities.governance import lanes\nimport agent_orchestration\n")
    records = [
        {
            "module": "agent_utilities.governance",
            "symbol": "lanes",
            "caller": "repository_manager/consumer.py",
            "class": "governance",
        },
        {
            "module": "agent_orchestration",
            "symbol": "agent_orchestration",
            "caller": "repository_manager/consumer.py",
            "class": "orchestration",
        },
    ]
    findings = _check(root, _write_inventory(root, records))
    assert findings == [], findings


def test_fixture_with_a_duplicate_disposition_fails(tmp_path: Path) -> None:
    root = _fixture_root(tmp_path)
    _plant(root, "import agent_orchestration\n")
    record = {
        "module": "agent_orchestration",
        "symbol": "agent_orchestration",
        "caller": "repository_manager/consumer.py",
        "class": "orchestration",
    }
    findings = _check(root, _write_inventory(root, [record, {**record, "class": "obsolete"}]))
    assert len(findings) == 1, findings
    assert "exactly one disposition" in findings[0]


def test_fixture_with_a_stale_record_fails(tmp_path: Path) -> None:
    root = _fixture_root(tmp_path)
    _plant(root, "import agent_orchestration\n")
    stale = {
        "module": "agent_orchestration.retired",
        "symbol": "x",
        "caller": "repository_manager/gone.py",
        "class": "obsolete",
    }
    findings = _check(root, _write_inventory(root, [stale]))
    assert len(findings) == 2, findings
    assert any("stale" in finding for finding in findings)
    assert any("unclassified" in finding for finding in findings)


def test_fixture_with_an_invalid_class_fails(tmp_path: Path) -> None:
    root = _fixture_root(tmp_path)
    _plant(root, "import agent_orchestration\n")
    record = {
        "module": "agent_orchestration",
        "symbol": "agent_orchestration",
        "caller": "repository_manager/consumer.py",
        "class": "misc",
    }
    findings = _check(root, _write_inventory(root, [record]))
    assert len(findings) == 1, findings
    assert "not one of" in findings[0]
