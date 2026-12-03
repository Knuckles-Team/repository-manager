"""A recorded engine standing behind the ``source.*`` transport."""

from __future__ import annotations

import base64
import re
import subprocess
from pathlib import Path
from typing import Any

from tests.history_identity_git_fixtures import _isolated_env, init_repo, run_git

_TRAILER = re.compile(r"^Git-Commit: ([0-9a-f]{40})$", re.MULTILINE)


class RecordedEngine:
    """Answers ``commit``/``history``/``land``/``blob`` and records every call.

    ``trees`` replays the tree id the engine computed for each commit sha; an
    entry in ``wrong_trees`` makes the engine answer a different tree.
    """

    def __init__(self, trees: dict[str, str] | None = None) -> None:
        self.trees = trees or {}
        self.wrong_trees: set[str] = set()
        self.history: list[dict[str, str]] = []
        self.files: dict[str, bytes] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.refuse: dict[str, str] = {}
        self.landed_revision = ""

    async def call(self, operation: str, payload: Any) -> dict[str, Any]:
        self.calls.append((operation, dict(payload)))
        if operation in self.refuse:
            return {"status": "refused", "reason": self.refuse[operation]}
        handler = getattr(self, f"_{operation}")
        return {"status": "ok", "result": handler(dict(payload))}

    def _commit(self, payload: dict[str, Any]) -> dict[str, Any]:
        sha = _TRAILER.search(payload["message"])
        key = sha.group(1) if sha else payload["operation_id"]
        tree = self.trees.get(key, key)
        if key in self.wrong_trees:
            tree = "0" * 40
        for change in payload["changes"]:
            if change["operation"] == "put":
                self.files[change["path"]] = base64.b64decode(change["content_base64"])
            else:
                self.files.pop(change["path"], None)
        self.history.append(
            {"revision": tree, "summary": payload["message"], "author": "importer"}
        )
        return {"revision": tree, "outcomes": []}

    def _history(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {"revision": payload["ref"], "entries": list(self.history)}

    def _land(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {"revision": self.landed_revision, "outcomes": []}

    def _blob(self, payload: dict[str, Any]) -> dict[str, Any]:
        content = self.files[payload["path"]]
        return {
            "content_base64": base64.b64encode(content).decode("ascii"),
            "revision": payload["ref"],
        }

    def _tree(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {"revision": payload["ref"], "entries": []}

    def _diff(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {"revision": payload["ref"], "entries": []}

    def _blame(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {"revision": payload["ref"], "lines": []}


def build_history(root: Path, count: int) -> tuple[Path, dict[str, str]]:
    """A repository of ``count`` linear commits; returns it and sha -> tree."""
    repo = init_repo(root / "repo")
    lines = []
    for i in range(count):
        data = f"content {i}\n"
        lines.append(
            f"commit refs/heads/main\ncommitter T <t@example.test> {1_700_000_000 + i} +0000\n"
            f"data {len(f'commit {i}')}\ncommit {i}\n"
            + f"M 100644 inline f{i % 7}.txt\ndata {len(data)}\n{data}\n"
        )
    subprocess.run(
        ["git", "-C", str(repo), "fast-import", "--quiet"],
        input="".join(lines).encode(),
        check=True,
        env=_isolated_env(),
    )
    run_git(repo, "reset", "-q", "--hard", "main")
    out = run_git(repo, "log", "--format=%H %T", "main")
    return repo, dict(line.split() for line in out.splitlines())
