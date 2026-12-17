"""``repository-manager rollout`` CLI adapter (RM-RELEASE-R009, R012, R014)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from repository_manager.rollout import DEFAULT_JOBS, run_rollout_action


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="repository-manager rollout",
        description=(
            "Move one package version through everything that depends on it.\n"
            "  rollout preview PACKAGE VERSION          the plan; writes nothing\n"
            "  rollout apply PACKAGE VERSION [--push]   commit, validate, push\n"
            "  rollout status PACKAGE VERSION           the ledger\n"
            "  rollout drift [PACKAGE]                  references behind the released version"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("action", choices=["preview", "apply", "status", "drift", "step"])
    p.add_argument("package", nargs="?", default="")
    p.add_argument("version", nargs="?", default="")
    p.add_argument(
        "--raise-floor",
        action="store_true",
        help="the floor must rise for every dependent, even where the range admits the version",
    )
    p.add_argument(
        "--push",
        action="store_true",
        help="push validated commits to the default branch (off by default)",
    )
    p.add_argument("--only", default="", help="comma-separated repository names")
    p.add_argument(
        "--jobs", type=int, default=None, help=f"parallelism (default {DEFAULT_JOBS})"
    )
    p.add_argument(
        "--source",
        choices=["origin", "worktree"],
        default="origin",
        help="read each repository at origin/<default> or from its working tree",
    )
    p.add_argument("--step", default="", help="with action step: the one step to run")
    p.add_argument("--repo", default="", help="with action step: the repository")
    p.add_argument(
        "--ecosystem",
        choices=["python", "rust", "node"],
        default="python",
        help="ecosystem of the package being moved",
    )
    p.add_argument(
        "--bump",
        choices=["patch", "minor", "major"],
        default="patch",
        help="the part an ordinary row's new version raises",
    )
    p.add_argument(
        "--ahead-bump",
        choices=["patch", "minor", "major"],
        default="minor",
        help="the part a row raises when the index or a tag is above main",
    )
    p.add_argument(
        "--fetch",
        action="store_true",
        help="fetch each repository's default branch first (moves refs only)",
    )
    p.add_argument(
        "--no-published",
        action="store_true",
        help="do not read the package index (offline)",
    )
    p.add_argument("--manifest", "-f", default=None, help="workspace.yml path")
    p.add_argument(
        "--workspace", "-w", default=None, help="workspace root (local checkouts)"
    )
    p.add_argument(
        "--config",
        default=None,
        help="propagation.yml path (executor, prepare, relock)",
    )
    p.add_argument(
        "--candidate", default="", help="candidate artifact handed to the executor"
    )
    p.add_argument(
        "--spec", default="none (dependency rollout)", help="Spec: trailer value"
    )
    p.add_argument(
        "--trailer", action="append", default=[], help="extra commit trailer line"
    )
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    return p


def _options(a: argparse.Namespace) -> dict[str, Any]:
    if a.action == "drift":
        out: dict[str, Any] = {"source": a.source, "published": not a.no_published}
    else:
        out = {
            "raise_floor": a.raise_floor,
            "bump": a.bump,
            "ahead_bump": a.ahead_bump,
            "push": a.push,
            "source": a.source,
            "fetch": a.fetch,
            "ecosystem": a.ecosystem,
            "step": a.step,
            "repo": a.repo,
            "published": not a.no_published,
            "only": tuple(x.strip() for x in a.only.split(",") if x.strip()),
            "candidate": a.candidate,
            "spec": a.spec,
            "trailers": tuple(a.trailer),
        }
        if a.jobs:
            out["jobs"] = a.jobs
    if a.workspace:
        out["workspace_root"] = Path(a.workspace)
    return out


def _version_note(row: dict) -> str:
    """``1.0.0 -> 1.1.0`` and, when the row took a version above main's, why."""

    if not row.get("new_version"):
        return ""
    note = f" {row.get('version')} -> {row['new_version']}"
    ahead = row.get("skipped_ahead")
    return note + (f" (skipped ahead: {ahead['reason']})" if ahead else "")


def _line(row: dict) -> str:
    if "reference" in row or "released" in row:
        return (
            f"  [{row.get('surface', 'main')}] {row['repo']:<40} {row['file']}:{row['line']} {row['package']} "
            f"{row.get('spec') or row.get('version')} -> {row['released']} ({row['reason']})"
        )
    refs = "; ".join(
        f"{r['file']} {r['package']} {r.get('spec') or r.get('version')} -> {r['new_spec']}"
        for r in row.get("references", [])
    )
    wait = f" waits for {','.join(row['waits_for'])}" if row.get("waits_for") else ""
    if row.get("release") not in {None, "none"}:
        wait += f" [release: {row['release']}]"
    wait += _version_note(row)
    return (
        f"  L{row.get('level', '?')} {row.get('name', row.get('repo')):<30} "
        f"{row.get('action', ''):<10} {row.get('state', ''):<10}{wait} {refs}".rstrip()
    )


FAILURES = {
    "failed",
    "validation_failed",
    "publish_failed",
    "release_failed",
    "image_failed",
    "stale",
}


def _print_text(a: argparse.Namespace, result: dict[str, Any]) -> None:
    print(f"{a.action} {a.package} {a.version}".rstrip())
    for row in result["rows"]:
        print(_line(row))
    for key, why in (result.get("unreadable") or {}).items():
        print(f"  unreadable {key}: {why}")
    print("summary:", json.dumps(result.get("counts", {})))
    for line in _notes(result):
        print(line)


def _notes(result: dict[str, Any]) -> list[str]:
    seed = result.get("seed")
    notes = []
    if seed and not seed["in_sync"]:
        notes.append(
            f"  packaged seed differs: {len(seed['missing_in_seed'])} missing, "
            f"{len(seed['extra_in_seed'])} extra"
        )
    if "receipt" in result:
        notes.append("receipt: " + json.dumps(result["receipt"], sort_keys=True))
    return notes


def _exit_code(action: str, result: dict[str, Any]) -> int:
    failed = any(r.get("state") in FAILURES for r in result["rows"])
    seed = result.get("seed")
    behind = action == "drift" and (result["rows"] or (seed and not seed["in_sync"]))
    return 1 if failed or behind else 0


def run_rollout_cli(argv: Sequence[str]) -> int:
    a = build_parser().parse_args(list(argv))
    try:
        result = run_rollout_action(
            a.action,
            package=a.package,
            version=a.version,
            manifest_path=Path(a.manifest) if a.manifest else None,
            config_path=Path(a.config) if a.config else None,
            **_options(a),
        )
    except (ValueError, RuntimeError) as exc:
        print(f"rollout: {exc}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        _print_text(a, result)
    return _exit_code(a.action, result)
