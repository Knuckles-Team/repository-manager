"""``repository-manager release-train`` CLI adapter (RM-RELEASE-R010 to R013)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from repository_manager.release_train import service, store
from repository_manager.release_train.machine import PACKAGE_EVENTS, TRAIN_EVENTS
from repository_manager.release_train.refusal import Refusal
from repository_manager.workspace_manifest import default_runtime_manifest_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="repository-manager release-train",
        description=(
            "One release train for the fleet: the order comes from declared dependencies.\n"
            "  release-train order                       the computed order and the phase findings\n"
            "  release-train plan ID                     save an ordered train of the unpublished packages\n"
            "  release-train status ID                   the saved train\n"
            "  release-train advance ID EVENT [PACKAGE]  one guarded event"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("action", choices=["order", "plan", "status", "advance"])
    p.add_argument("train", nargs="?", default="")
    p.add_argument(
        "event", nargs="?", default="", choices=["", *TRAIN_EVENTS, *PACKAGE_EVENTS]
    )
    p.add_argument("package", nargs="?", default=None)
    p.add_argument("--manifest", "-f", default=None, help="workspace.yml path")
    p.add_argument(
        "--workspace", "-w", default=None, help="workspace root (local checkouts)"
    )
    p.add_argument(
        "--only", default="", help="comma-separated package or repository names"
    )
    p.add_argument(
        "--evidence",
        type=Path,
        default=None,
        help="begin_publish: the candidate evidence file",
    )
    p.add_argument("--signer", default="")
    p.add_argument("--reason", default="")
    p.add_argument(
        "files", nargs="*", type=Path, help="begin_publish: the exact files to publish"
    )
    return p


def _plan(a: argparse.Namespace, manifest: Path, root: Path) -> dict[str, Any]:
    only = tuple(x.strip() for x in a.only.split(",") if x.strip())
    return service.plan_train(a.train, manifest, root, only=only)


def _advance(a: argparse.Namespace, manifest: Path, root: Path) -> dict[str, Any]:
    return service.advance_train(
        a.train,
        a.event,
        a.package,
        evidence=a.evidence,
        files=a.files,
        signer=a.signer,
        reason=a.reason,
    )


ACTIONS: dict[str, Callable[[argparse.Namespace, Path, Path], dict[str, Any]]] = {
    "order": lambda a, manifest, root: service.order_report(manifest, root),
    "plan": _plan,
    "status": lambda a, manifest, root: store.load(store.path_of(a.train)),
    "advance": _advance,
}


def run_release_train_cli(argv: Sequence[str]) -> int:
    a = build_parser().parse_args(list(argv))
    manifest = Path(a.manifest) if a.manifest else default_runtime_manifest_path()
    root = Path(a.workspace) if a.workspace else manifest.parent
    try:
        result = ACTIONS[a.action](a, manifest, root)
    except Refusal as refusal:
        print(f"release-train: REFUSED {refusal}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 1 if a.action == "order" and result["phase_findings"] else 0
