#!/usr/bin/env python3
"""RM-CONNECTOR-R002: the orchestration import inventory gate.

The spec row (``specs/connector-boundary/requirements.md``) inventories every
production and test import drawn from the orchestration package and
classifies each as orchestration, connector transport, governance or obsolete.
This script is the row's planned check, walking ``repository_manager/`` and
``tests/`` with ``ast`` in the style of ``check_import_safety.py``. No module
is imported or executed.

Contract:

* An orchestration import is a static import whose module is under one of
  ``ORCHESTRATION_NAMESPACES``, or an ``importlib.import_module`` /
  ``__import__`` call whose literal first argument is under one of them.
* Every orchestration import must have exactly one record in
  ``scripts/import_inventory.json`` -- a JSON list of objects holding
  ``module``, ``symbol``, ``caller`` and ``class``. A missing record is an
  unclassified import; a duplicated or stale record is a finding; ``class``
  must be one of the four names the row accepts. ``symbol`` is the imported
  attribute for ``from`` imports and the name bound in the caller for plain
  ``import`` forms; a dynamic module import holds no symbol and records the
  empty string.
* A dynamic import with a non-literal name is a failure, not a class: it can
  never hold a disposition. The failure applies inside the scan's own scope:
  a non-literal dynamic import fails when the file holding it is an
  orchestration consumer -- a file that itself draws at least one import from
  the orchestration package -- because such a file's dynamic imports cannot
  be excluded from the orchestration scan. A file with no orchestration import
  has no dynamic import in scope. The row's "today no import from the
  orchestration package exists in the code" clause is what keeps the
  committed inventory empty, and the check asserts that.

The row never gives the orchestration package a dotted name; this repository's
own history does. The retired inventory (``docs/development/orchestration-import-inventory.json``,
since removed) scoped the historic ``agent_orchestration`` namespace and its
current carrier ``agent_utilities`` (see also the CHANGELOG merge-queue port
record and ``specs/development-governance/plan.md``'s "agent orchestration
package"). ``ORCHESTRATION_NAMESPACES`` below is the single definition the
connector boundary test reuses.

Stdlib-only, like ``check_import_safety.py``, so the pre-commit tier needs no
environment sync. Usage::

    python3 scripts/check_import_inventory.py
    python3 scripts/check_import_inventory.py --root . --inventory scripts/import_inventory.json
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

#: The orchestration package's namespaces (module docstring: where the names
#: come from). The connector boundary test reuses this constant.
ORCHESTRATION_NAMESPACES = ("agent_orchestration", "agent_utilities")

#: The four dispositions a record may carry, as the row accepts them.
CLASSES = ("orchestration", "connector transport", "governance", "obsolete")

#: The record fields the row names, in the row's order.
FIELDS = ("module", "symbol", "caller", "class")

#: The directories the row says the check walks.
SCAN_DIRS = ("repository_manager", "tests")

RecordKey = tuple[str, str, str]


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _source_files(root: Path) -> list[Path]:
    """Every ``.py`` file under the scanned directories, checkout-style."""
    files: list[Path] = []
    for name in SCAN_DIRS:
        directory = root / name
        if directory.is_dir():
            files.extend(
                path
                for path in directory.rglob("*.py")
                if path.is_file() and "__pycache__" not in path.parts
            )
    return sorted(files)


def _scan_directory_findings(root: Path) -> list[str]:
    """A missing scan directory would pass the gate vacuously; say so."""
    return [
        f"{root / name}: scan directory missing"
        for name in SCAN_DIRS
        if not (root / name).is_dir()
    ]


def _namespace_of(module: str) -> str | None:
    """The orchestration namespace a dotted module path sits under, if any."""
    top = module.split(".", 1)[0]
    return top if top in ORCHESTRATION_NAMESPACES else None


def _loader_aliases(tree: ast.Module) -> tuple[set[str], set[str]]:
    """Names bound to ``importlib`` and to ``importlib.import_module``."""
    module_aliases: set[str] = set()
    function_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "importlib":
                    module_aliases.add(alias.asname or "importlib")
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            if node.module == "importlib":
                for alias in node.names:
                    if alias.name == "import_module":
                        function_aliases.add(alias.asname or "import_module")
    return module_aliases, function_aliases


def _is_dynamic_import_call(
    node: ast.Call, module_aliases: set[str], function_aliases: set[str]
) -> bool:
    func = node.func
    if isinstance(func, ast.Attribute) and func.attr == "import_module":
        return isinstance(func.value, ast.Name) and func.value.id in module_aliases
    if isinstance(func, ast.Name):
        return func.id in function_aliases or func.id == "__import__"
    return False


def _literal_name(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _static_orchestration_imports(tree: ast.Module) -> list[tuple[int, str, str]]:
    """``(line, module, symbol)`` of static imports from the namespaces."""
    found: list[tuple[int, str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _namespace_of(alias.name) is not None:
                    bound = alias.asname or alias.name.split(".", 1)[0]
                    found.append((node.lineno, alias.name, bound))
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            if node.module is not None and _namespace_of(node.module) is not None:
                for alias in node.names:
                    found.append((node.lineno, node.module, alias.name))
    return found


def _dynamic_observations(tree: ast.Module) -> tuple[list[tuple[int, str]], list[int]]:
    """Literal dynamic import targets, plus the non-literal call's lines."""
    module_aliases, function_aliases = _loader_aliases(tree)
    literals: list[tuple[int, str]] = []
    non_literal_lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not _is_dynamic_import_call(node, module_aliases, function_aliases):
            continue
        argument = node.args[0] if node.args else None
        name = _literal_name(argument)
        if name is None:
            non_literal_lines.append(node.lineno)
        else:
            literals.append((node.lineno, name))
    return literals, non_literal_lines


def _orchestration_observations(
    root: Path, trees: list[tuple[Path, ast.Module]]
) -> tuple[list[dict[str, str | int]], list[dict[str, str | int]]]:
    """Import observations to match against records, plus dynamic failures.

    An observation is ``{caller, line, module, symbol}``. A dynamic failure
    site is ``{caller, line}``: a non-literal dynamic import inside a file
    that is itself an orchestration consumer (it draws at least one import
    from the orchestration package, static or literal-dynamic).
    """
    matched: list[dict[str, str | int]] = []
    failures: list[dict[str, str | int]] = []
    for path, tree in trees:
        caller = path.relative_to(root).as_posix()
        file_observations: list[dict[str, str | int]] = []
        for line, module, symbol in _static_orchestration_imports(tree):
            file_observations.append(
                {"caller": caller, "line": line, "module": module, "symbol": symbol}
            )
        literals, non_literal_lines = _dynamic_observations(tree)
        for line, name in literals:
            if _namespace_of(name) is not None:
                file_observations.append(
                    {"caller": caller, "line": line, "module": name, "symbol": ""}
                )
        if file_observations:
            matched.extend(file_observations)
            failures.extend(
                {"caller": caller, "line": line} for line in non_literal_lines
            )
    return matched, failures


def _load_records(inventory_path: Path) -> tuple[list[dict], list[str]]:
    """The inventory's records plus format findings."""
    findings: list[str] = []
    try:
        payload = json.loads(inventory_path.read_text(encoding="utf-8"))
    except OSError as exc:
        return [], [f"{inventory_path}: inventory file cannot be read: {exc}"]
    except json.JSONDecodeError as exc:
        return [], [f"{inventory_path}: invalid JSON: {exc}"]
    if not isinstance(payload, list):
        return [], [f"{inventory_path}: the inventory must be a JSON list of records"]
    records: list[dict] = []
    for index, record in enumerate(payload):
        if not isinstance(record, dict):
            findings.append(f"{inventory_path}: record #{index}: not a JSON object")
            continue
        records.append(record)
    return records, findings


def _record_key(record: dict) -> RecordKey | None:
    for field in FIELDS:
        if not isinstance(record.get(field), str):
            return None
    return (record["caller"], record["module"], record["symbol"])


def _record_findings(
    records: list[dict], inventory_path: Path
) -> tuple[dict[RecordKey, int], list[str]]:
    """One count per record key, plus the records' own format findings."""
    counts: dict[RecordKey, int] = {}
    findings: list[str] = []
    for index, record in enumerate(records):
        key = _record_key(record)
        if key is None:
            findings.append(
                f"{inventory_path}: record #{index}: each record holds "
                f"{', '.join(FIELDS)} as strings"
            )
            continue
        counts[key] = counts.get(key, 0) + 1
        if record["class"] not in CLASSES:
            findings.append(
                f"{inventory_path}: record #{index}: class {record['class']!r} is "
                f"not one of {', '.join(CLASSES)}"
            )
    return counts, findings


def _disposition_findings(
    matched: list[dict[str, str | int]], counts: dict[RecordKey, int]
) -> list[str]:
    """Every orchestration import must hold exactly one record."""
    findings: list[str] = []
    for observation in matched:
        key: RecordKey = (
            str(observation["caller"]),
            str(observation["module"]),
            str(observation["symbol"]),
        )
        count = counts.get(key, 0)
        where = f"{key[0]}:{observation['line']}"
        what = f"{key[1]} ({key[2] or 'the module itself'})"
        if count == 0:
            findings.append(
                f"{where}: unclassified orchestration import: {what} has no inventory record"
            )
        elif count > 1:
            findings.append(
                f"{where}: {count} inventory records for {what}; every import has "
                f"exactly one disposition"
            )
    return findings


def _stale_findings(
    records: list[dict],
    matched: list[dict[str, str | int]],
    inventory_path: Path,
) -> list[str]:
    """A record that matches no import in the tree is stale."""
    observed = {
        (str(item["caller"]), str(item["module"]), str(item["symbol"]))
        for item in matched
    }
    findings: list[str] = []
    for index, record in enumerate(records):
        key = _record_key(record)
        if key is None or key in observed:
            continue
        symbol = key[2] or "the module itself"
        findings.append(
            f"{inventory_path}: record #{index}: stale: {key[1]} ({symbol}) at "
            f"{key[0]} matches no import in the tree"
        )
    return findings


def _dynamic_findings(failures: list[dict[str, str | int]]) -> list[str]:
    return [
        f"{item['caller']}:{item['line']}: non-literal dynamic import cannot hold "
        f"a disposition (a dynamic import with a non-literal name is a failure, "
        f"not a class)"
        for item in failures
    ]


def check_tree(root: Path, inventory_path: Path) -> list[str]:
    """Every finding of the inventory check; empty means the gate passes."""
    trees, parse_findings = _parse_trees(root)
    records, load_findings = _load_records(inventory_path)
    counts, record_findings = _record_findings(records, inventory_path)
    matched, failures = _orchestration_observations(root, trees)
    return [
        *_scan_directory_findings(root),
        *parse_findings,
        *load_findings,
        *record_findings,
        *_disposition_findings(matched, counts),
        *_stale_findings(records, matched, inventory_path),
        *_dynamic_findings(failures),
    ]


def _parse_trees(root: Path) -> tuple[list[tuple[Path, ast.Module]], list[str]]:
    """Parse every scanned source file; parse failures are findings."""
    trees: list[tuple[Path, ast.Module]] = []
    findings: list[str] = []
    for path in _source_files(root):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError) as exc:
            relative = path.relative_to(root).as_posix()
            findings.append(
                f"{relative}: parse failed: {type(exc).__name__}: {exc}"
            )
            continue
        trees.append((path, tree))
    return trees, findings


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--root", type=Path, default=_repo_root(), help="repository root to scan"
    )
    parser.add_argument(
        "--inventory",
        type=Path,
        default=None,
        help="inventory JSON (default: <root>/scripts/import_inventory.json)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    root: Path = args.root
    inventory = args.inventory or root / "scripts" / "import_inventory.json"
    findings = check_tree(root, inventory)
    print(
        f"import-inventory: checked {len(_source_files(root))} files under "
        f"{', '.join(name + '/' for name in SCAN_DIRS)}; inventory {inventory}"
    )
    if findings:
        print(f"import-inventory: {len(findings)} finding(s) FAILED:")
        for finding in findings:
            print(f"  {finding}")
        return 1
    print("import-inventory: every orchestration import has one disposition and none is dynamic")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
