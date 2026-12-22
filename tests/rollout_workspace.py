"""A fixture workspace of real git repositories and a fake toolchain for the rollout tests.

Five levels: ``core-lib`` <- ``svc-a`` / ``svc-b`` <- ``svc-c`` (depends on core-lib AND
svc-a) <- ``svc-d`` (pins svc-c) <- ``svc-e`` (pins svc-d); plus ``lone``, which depends
on nothing. Git is real (a bare origin per repository); only the tools whose network or
build the tests must not need (uv, pipelines-connector, pre-commit) are faked.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from repository_manager.rollout import Completed

GIT_ENV = {
    "GIT_AUTHOR_NAME": "Test Owner",
    "GIT_AUTHOR_EMAIL": "owner@example.org",
    "GIT_COMMITTER_NAME": "Test Owner",
    "GIT_COMMITTER_EMAIL": "owner@example.org",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_SYSTEM": os.devnull,
}


def git(path: Path, *args: str) -> str:
    env = {**os.environ, **GIT_ENV}
    res = subprocess.run(
        ["git", "-C", str(path), *args], capture_output=True, text=True, env=env
    )
    assert res.returncode == 0, res.stderr
    return res.stdout.strip()


def pyproject(name: str, version: str, deps: Sequence[str], extra: str = "") -> str:
    listed = ", ".join(f'"{d}"' for d in deps)
    return f'[project]\nname = "{name}"\nversion = "{version}"\ndependencies = [{listed}]\n{extra}'


def lock(name: str, version: str, **locked: str) -> str:
    out = "version = 1\n"
    out += f'[[package]]\nname = "{name}"\nversion = "{version}"\nsource = {{ editable = "." }}\n'
    for dep, ver in locked.items():
        out += f'[[package]]\nname = "{dep.replace("_", "-")}"\nversion = "{ver}"\n'
    return out


SPEC = {
    "core-lib": ("1.1.0", {}, {}),
    "svc-a": ("2.0.0", {"core-lib": ">=1.0,<1.1"}, {"core_lib": "1.0.0"}),
    "svc-b": ("2.1.0", {"core-lib": ">=1.0,<2"}, {"core_lib": "1.0.0"}),
    "svc-c": (
        "3.0.0",
        {"core-lib": ">=1.0,<1.1", "svc-a": "==2.0.0"},
        {"core_lib": "1.0.0", "svc_a": "2.0.0"},
    ),
    "svc-d": ("4.0.0", {"svc-c": "==3.0.0"}, {"svc_c": "3.0.0"}),
    "svc-e": ("5.0.0", {"svc-d": "==4.0.0"}, {"svc_d": "4.0.0"}),
    "lone": ("0.1.0", {}, {}),
}


def repo_files(name: str) -> dict[str, str]:
    version, deps, locked = SPEC[name]
    listed = [f"{d}{spec}" for d, spec in deps.items()] + ["requests>=2"]
    files = {
        "pyproject.toml": pyproject(name, version, listed),
        "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n## [0.0.1] - 2026-01-01\n",
        "README.md": f"{name}\n",
    }
    if name not in {"core-lib", "lone"}:
        files[".github/workflows/ci.yml"] = (
            "jobs:\n  ci:\n    uses: org/pipelines/.github/workflows/connector_pipeline.yml@main\n"
        )
    if locked:
        files["uv.lock"] = lock(name, version, **locked)
    return files


class Workspace:
    """Real repositories under ``root`` with a bare origin each, and a manifest."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.root = tmp / "ws"
        self.origins = tmp / "origins"
        self.names: list[str] = []
        for name in SPEC:
            self.add(name, repo_files(name), SPEC[name][0])

    def add(self, name: str, files: dict[str, str], tag: str | None) -> Path:
        origin = self.origins / f"{name}.git"
        origin.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True
        )
        path = self.root / "arbora" / name
        path.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", "-b", "main", str(path)], check=True)
        git(path, "remote", "add", "origin", str(origin))
        git(path, "config", "user.name", "Test Owner")
        git(path, "config", "user.email", "owner@example.org")
        for rel, text in files.items():
            (path / rel).parent.mkdir(parents=True, exist_ok=True)
            (path / rel).write_text(text, encoding="utf-8")
        git(path, "add", "--", *files)
        git(path, "commit", "-q", "-m", "init")
        git(path, "push", "-q", "origin", "main")
        git(path, "fetch", "-q", "origin")
        git(path, "remote", "set-head", "origin", "main")
        if tag:
            git(path, "tag", f"v{tag}")
        self.names.append(name)
        return path

    def manifest(self) -> dict[str, Any]:
        return {
            "name": "fixture",
            "path": "${REPOSITORY_MANAGER_WORKSPACE_ROOT}/.",
            "subdirectories": {
                "arbora": {
                    "repositories": [
                        {"url": f"https://github.com/org/{n}.git"} for n in self.names
                    ]
                }
            },
        }

    def path(self, name: str) -> Path:
        return self.root / "arbora" / name

    def origin_head(self, name: str) -> str:
        return git(self.origins / f"{name}.git", "rev-parse", "main")

    def origin_file(self, name: str, rel: str) -> str:
        return git(self.origins / f"{name}.git", "show", f"main:{rel}")


def _digest(*parts: str) -> str:
    import hashlib

    return "sha256:" + hashlib.sha256("/".join(parts).encode()).hexdigest()


class FakeTools:
    """git is real; uv, pipelines-connector, pre-commit and the executor are fakes."""

    def __init__(self, released: dict[str, str] | None = None) -> None:
        self.released = released or {
            "core-lib": "1.2.0",
            "svc-a": "2.0.1",
            "svc-c": "3.0.1",
            "svc-d": "4.0.1",
            "rcore": "1.1.0",
            "ncore": "1.1.0",
        }
        self.calls: list[tuple[list[str], str]] = []
        self.fail_tests: set[str] = set()
        self.fail_publish: set[str] = set()
        self.archived: list[str] = []
        self.served: dict[str, str] = {}
        self.order: list[tuple[str, str]] = []
        self.imaged: list[str] = []
        self.publishes_for: dict[str, str] = {}
        self.interrupt_on: str | None = None
        self.running = 0
        self.max_running = 0
        self.tested: list[str] = []
        #: Set by a test that must prove two executor calls truly overlap.
        #: ``False`` keeps every other rollout test's immediate behavior.
        self.test_overlap = False
        self._lock = threading.Lock()
        self._entered = threading.Condition(self._lock)

    def __call__(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None = None,
        timeout: int | None = None,
    ) -> Completed:
        argv = list(argv)
        with self._lock:
            self.calls.append((argv, str(cwd)))
        head = argv[0]
        if head == "git":
            return self._git(argv, cwd)
        handler = {
            "uv": self._uv,
            "cargo": self._cargo,
            "npm": self._npm,
            "pipelines-connector": self._version,
            "run-tests": self._tests,
            "publish-it": self._publish,
            "release-it": self._release,
            "image-it": self._image,
        }.get(head)
        if handler:
            return handler(argv, cwd)
        if argv[:3] == ["gh", "repo", "list"]:
            return Completed(0, "\n".join(self.archived))
        if head in {"pre-commit", "pipelines-hook", "prepare-it"}:
            return self._misc(argv, cwd)
        raise AssertionError(f"unexpected call {argv}")

    def _git(self, argv: list[str], cwd: Path | None) -> Completed:
        env = {**os.environ, **GIT_ENV}
        res = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, env=env)
        return Completed(res.returncode, res.stdout, res.stderr)

    def _uv(self, argv: list[str], cwd: Path | None) -> Completed:
        assert cwd is not None
        text = (cwd / "pyproject.toml").read_text(encoding="utf-8")
        name = re.search(r'^name = "([^"]+)"', text, re.M).group(1)  # type: ignore[union-attr]
        version = re.search(r'^version = "([^"]+)"', text, re.M).group(1)  # type: ignore[union-attr]
        old = (
            (cwd / "uv.lock").read_text(encoding="utf-8")
            if (cwd / "uv.lock").is_file()
            else ""
        )
        entries = dict(
            re.findall(r'name = "([^"]+)"\nversion = "([^"]+)"\n(?!source)', old)
        )
        if "--upgrade-package" in argv:
            pkg = argv[argv.index("--upgrade-package") + 1]
            entries[pkg] = self.released[pkg]
        out = (
            "version = 1\n"
            + f'[[package]]\nname = "{name}"\nversion = "{version}"\nsource = {{ editable = "." }}\n'
        )
        for dep, ver in sorted(entries.items()):
            out += f'[[package]]\nname = "{dep}"\nversion = "{ver}"\n'
        (cwd / "uv.lock").write_text(out, encoding="utf-8")
        return Completed(0)

    def _cargo(self, argv: list[str], cwd: Path | None) -> Completed:
        """``cargo update``: ``--package X`` records the released X; ``--workspace`` the own version."""

        assert cwd is not None and argv[:2] == ["cargo", "update"]
        lock = cwd / "Cargo.lock"
        text = lock.read_text(encoding="utf-8")
        if argv[2] == "--workspace":
            toml = (cwd / "Cargo.toml").read_text(encoding="utf-8")
            own = re.search(r'name = "([^"]+)"\nversion = "([^"]+)"', toml)
            assert own is not None
            pkg, version = own.group(1), own.group(2)
        else:
            pkg, version = argv[3], self.released[argv[3]]
        lock.write_text(
            re.sub(rf'(name = "{pkg}"\nversion = )"[^"]+"', rf'\1"{version}"', text),
            encoding="utf-8",
        )
        return Completed(0)

    def _npm(self, argv: list[str], cwd: Path | None) -> Completed:
        """``npm install --package-lock-only``: the lock follows the manifest's pins."""

        assert cwd is not None and "--package-lock-only" in argv
        manifest = json.loads((cwd / "package.json").read_text(encoding="utf-8"))
        lock = json.loads((cwd / "package-lock.json").read_text(encoding="utf-8"))
        for name, spec in (manifest.get("dependencies") or {}).items():
            entry = lock["packages"].get(f"node_modules/{name}")
            if entry is not None:
                entry["version"] = self.released.get(name, spec)
        (cwd / "package-lock.json").write_text(
            json.dumps(lock, indent=2) + "\n", encoding="utf-8"
        )
        return Completed(0)

    def _version(self, argv: list[str], cwd: Path | None) -> Completed:
        root = Path(argv[argv.index("--root") + 1])
        path = root / "pyproject.toml"
        text = path.read_text(encoding="utf-8")
        path.write_text(
            re.sub(
                r'^version = "[^"]+"',
                f'version = "{argv[-1]}"',
                text,
                count=1,
                flags=re.M,
            ),
            encoding="utf-8",
        )
        return Completed(0)

    def _misc(self, argv: list[str], cwd: Path | None) -> Completed:
        if argv[0] == "prepare-it":
            assert cwd is not None
            (cwd / "PREPARED.txt").write_text("prepared\n", encoding="utf-8")
        return Completed(0)

    def _publish(self, argv: list[str], cwd: Path | None) -> Completed:
        if argv[1] in self.fail_publish:
            return Completed(1, "", "upload refused")
        if len(argv) > 2:
            self.served[argv[1]] = argv[2]  # the index serves it now
        self.order.extend([("publish", argv[1])] * (len(argv) > 2))
        return Completed(0)

    def _release(self, argv: list[str], cwd: Path | None) -> Completed:
        return Completed(
            0, f"released {argv[1]} {argv[2]}\n{_digest(argv[1], argv[2])}\n"
        )

    def _image(self, argv: list[str], cwd: Path | None) -> Completed:
        self.imaged.append(argv[1])
        self.order.append(("image", argv[1]))
        return Completed(
            0, f"built {argv[1]}\n{_digest('image-' + argv[1], argv[2])}\n"
        )

    def _tests(self, argv: list[str], cwd: Path | None) -> Completed:
        name = argv[1]
        with self._lock:
            self.running += 1
            self.max_running = max(self.max_running, self.running)
            self.tested.append(name)
            self._entered.notify_all()
        try:
            if self.test_overlap:
                # Stay inside until a second call has entered. A serial
                # implementation never gets there, and the suite's own limit
                # for one test ends it; no wait here depends on the host's speed.
                with self._entered:
                    self._entered.wait_for(lambda: self.max_running >= 2)
            if self.interrupt_on == name:
                self.interrupt_on = None
                raise KeyboardInterrupt
            return (
                Completed(1, "", "FAILED test_x - boom")
                if name in self.fail_tests
                else Completed(0, "ok", "")
            )
        finally:
            with self._lock:
                self.running -= 1

    def called(self, head: str) -> list[list[str]]:
        return [a for a, _ in self.calls if a[0] == head]
