"""RM-CONNECTOR-R001: connector SDK boundary proofs.

The row (``specs/connector-boundary/requirements.md``) requires that no
module under ``repository_manager/`` imports a private SDK module or the
orchestration package, and that the dependency is declared once as
``scion-sdk[mcp]`` in ``pyproject.toml``.

"Private SDK module" is not a list the row names, so this test gives it the
operational meaning Python gives a private module: any ``scion_sdk`` module
path carrying a dot-segment that starts with ``_`` (``scion_sdk._internal``,
``scion_sdk.mcp._dispatch``). The orchestration package's namespaces are the
single definition carried by ``scripts/check_import_inventory.py``
(RM-CONNECTOR-R002), reused here rather than retyped. The production-file
walk is ``check_import_safety.source_files_for_package``, the same walker
the platform-import gate uses -- no second walker.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import tomllib
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
SAFETY = ROOT / "scripts" / "check_import_safety.py"
INVENTORY = ROOT / "scripts" / "check_import_inventory.py"
PYPROJECT = ROOT / "pyproject.toml"

#: The SDK package's import name; the row calls it the public scion-sdk API.
SDK_ROOT = "scion_sdk"


def _load_script(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


safety = _load_script("check_import_safety_boundary", SAFETY)
inventory = _load_script("check_import_inventory_boundary", INVENTORY)

NAMESPACES: tuple[str, ...] = inventory.ORCHESTRATION_NAMESPACES


def _private_sdk_hit(module: str) -> str | None:
    """The private ``scion_sdk`` module path, when the path is private."""
    if module != SDK_ROOT and not module.startswith(SDK_ROOT + "."):
        return None
    if any(segment.startswith("_") for segment in module.split(".")):
        return module
    return None


def _orchestration_hit(module: str) -> str | None:
    """The orchestration package import, when the module sits under it."""
    if module.split(".", 1)[0] in NAMESPACES:
        return module
    return None


def _static_imports(tree: ast.Module) -> list[tuple[int, str]]:
    """``(line, module)`` of every static import in the tree."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.lineno, node.module))
    return found


def _boundary_findings(path: Path, tree: ast.Module) -> list[str]:
    """Every boundary violation in one parsed module, static and dynamic."""
    findings: list[str] = []
    observations = _static_imports(tree)
    literals, _ = inventory._dynamic_observations(tree)
    observations.extend((line, name) for line, name in literals)
    for lineno, module in observations:
        private = _private_sdk_hit(module)
        if private is not None:
            findings.append(f"{path}:{lineno}: private SDK module import: {private}")
        orchestration = _orchestration_hit(module)
        if orchestration is not None:
            findings.append(
                f"{path}:{lineno}: orchestration import outside the boundary: "
                f"{orchestration}"
            )
    return findings


def _scan(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return _boundary_findings(path, tree)


def _distribution_name(requirement: str) -> str:
    """The distribution name a PEP 508 requirement string carries."""
    name = requirement
    for stop in "[<>=!~; \t":
        name = name.split(stop, 1)[0]
    return name.strip()


# spec: RM-CONNECTOR-R001
def test_no_private_sdk_or_orchestration_import_in_production_modules() -> None:
    files = safety.source_files_for_package("repository_manager")
    assert files, "the production package is not discoverable"
    findings: list[str] = []
    for path in files:
        findings.extend(_scan(path))
    assert findings == [], "\n".join(findings)


# spec: RM-CONNECTOR-R001
def test_scion_sdk_mcp_dependency_is_declared_once() -> None:
    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    dependencies: list[str] = pyproject["project"]["dependencies"]
    declared = [dep for dep in dependencies if _distribution_name(dep) == "scion-sdk"]
    assert len(declared) == 1, f"scion-sdk declared {len(declared)} times: {declared}"
    assert declared[0].startswith("scion-sdk[mcp]"), declared[0]


def test_fixture_with_a_private_sdk_import_is_caught(tmp_path: Path) -> None:
    path = tmp_path / "private_importer.py"
    path.write_text(
        "from scion_sdk.governance._lanes import LaneRegistry\n", encoding="utf-8"
    )
    findings = _scan(path)
    assert len(findings) == 1, findings
    assert "private SDK module import" in findings[0]
    assert "scion_sdk.governance._lanes" in findings[0]


def test_fixture_with_an_orchestration_import_is_caught(tmp_path: Path) -> None:
    path = tmp_path / "boundary_leak.py"
    path.write_text("import agent_orchestration.graph\n", encoding="utf-8")
    findings = _scan(path)
    assert len(findings) == 1, findings
    assert "orchestration import outside the boundary" in findings[0]
    assert "agent_orchestration.graph" in findings[0]


def test_fixture_with_a_dynamic_private_sdk_import_is_caught(tmp_path: Path) -> None:
    path = tmp_path / "dynamic_importer.py"
    path.write_text(
        "import importlib\n"
        "\n"
        "\n"
        "def load():\n"
        '    return importlib.import_module("scion_sdk._registry")\n',
        encoding="utf-8",
    )
    findings = _scan(path)
    assert len(findings) == 1, findings
    assert "private SDK module import" in findings[0]
    assert "scion_sdk._registry" in findings[0]


def test_fixture_with_public_sdk_imports_passes(tmp_path: Path) -> None:
    path = tmp_path / "public_importer.py"
    path.write_text(
        "from scion_sdk.mcp import create_mcp_server\nimport scion_sdk\n",
        encoding="utf-8",
    )
    findings = _scan(path)
    assert findings == [], findings
