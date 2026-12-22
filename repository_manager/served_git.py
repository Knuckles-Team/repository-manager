"""The served form of the free Git command.

``Git.git_action`` runs any program for this package's own callers. A client of
the connector gets :class:`ServedGit` instead: the same operations, with a
``git_action`` that runs a listed Git command and refuses what would run another
program, act on another repository, skip a hook or overwrite a remote branch.
"""

from __future__ import annotations

import re
import shlex
from pathlib import PurePosixPath
from typing import Any

from repository_manager.models import GitError, GitResult
from repository_manager.repository_manager import Git

#: The Git commands a client may run. A global option (``-c``, ``-C``,
#: ``--git-dir``) stands before the command, so it never matches this list.
COMMANDS = frozenset(
    "add blame branch checkout cherry-pick commit describe diff fetch log ls-files "
    "merge mv pull push rebase reset restore rev-parse revert rm show status switch "
    "tag".split()
)
#: The commands that talk to a remote take only these options.
REMOTE_COMMANDS = frozenset({"fetch", "pull", "push"})
REMOTE_OPTIONS = frozenset(
    "--all --atomic --delete --dry-run --ff-only --follow-tags --no-rebase --no-tags "
    "--porcelain --prune --quiet --rebase --set-upstream --tags --unshallow --verbose "
    "-d -p -q -u -v".split()
)
#: Refused with every command, also when shortened as Git allows.
REFUSED_OPTIONS = ("--exec", "--ext-diff", "--no-index", "--no-verify", "--output")
#: The short options of ``git commit`` that take the rest of the word as value.
_COMMIT_VALUE = "CFSmctu"
_REMOTE_NAME = re.compile(r"[A-Za-z0-9][\w.-]*")


def _option_refusal(command: str, argument: str) -> str | None:
    """Why ``argument`` is refused as an option of ``command``."""
    name = argument.partition("=")[0]
    if command in REMOTE_COMMANDS:
        return None if name in REMOTE_OPTIONS else f"the option {name}"
    if name.startswith("--"):
        shortened = len(name) > 2 and any(o.startswith(name) for o in REFUSED_OPTIONS)
        return f"the option {name}" if shortened else None
    flags = argument[1:]
    if command == "commit":
        flags = re.split(f"[{_COMMIT_VALUE}]", flags, maxsplit=1)[0]
    refused = {"commit": "n", "rebase": "x"}.get(command)
    return f"the option -{refused}" if refused and refused in flags else None


def _options_refusal(command: str, arguments: list[str]) -> str | None:
    """Why the first inadmissible option among ``arguments`` is refused."""
    options = (a for a in arguments if a.startswith("-"))
    return next(filter(None, (_option_refusal(command, o) for o in options)), None)


def _remote_refusal(command: str, positional: list[str]) -> str | None:
    """Why the remote or a refspec of ``command`` is refused."""
    if positional and not _REMOTE_NAME.fullmatch(positional[0]):
        return "a remote that is not a configured name"
    if command == "push" and any(p.startswith("+") for p in positional):
        return "a forced refspec"
    return None


def _outside(path: str) -> bool:
    return path.startswith("/") or ".." in PurePosixPath(path).parts


def _positional_refusal(command: str, positional: list[str]) -> str | None:
    """Why a remote, a refspec or a path of ``command`` is refused."""
    if command in REMOTE_COMMANDS:
        return _remote_refusal(command, positional)
    if command == "diff" and any(map(_outside, positional)):
        return "a path outside the repository"
    return None


def _split(command: str) -> list[str]:
    """The words of ``command``, or none when its quoting is invalid."""
    try:
        return shlex.split(command)
    except ValueError:
        return []


def refusal(command: str) -> str | None:
    """What makes ``command`` inadmissible, or ``None`` when it may run."""
    program, name, *arguments = [*_split(command), "", ""]
    if program != "git" or not name:
        return "a command that does not start with git"
    if name not in COMMANDS:
        return f"git {name}"
    positional = [a for a in arguments if a and not a.startswith("-")]
    return _options_refusal(name, arguments) or _positional_refusal(name, positional)


class ServedGit:
    """``Git`` as a client reaches it: every operation, a bounded ``git_action``."""

    def __init__(self, git: Git) -> None:
        self._git = git

    def __getattr__(self, name: str) -> Any:
        return getattr(self._git, name)

    # Row: CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R022
    def git_action(
        self,
        command: str,
        path: str | None = None,
        quiet: bool = False,
        timeout: int = 1800,
        raw_output: bool = False,
    ) -> GitResult:
        """Run one Git command in a repository, for example ``git status``.

        The command starts with ``git`` and one of its working commands. Refused:
        any other program, global options, options that run a program or write a
        file, a remote given as an address, a forced push and skipped hooks.
        """
        if why := refusal(command):
            message = f"COMMAND_REFUSED: {why} is not permitted"
            return GitResult(
                status="error", data=message, error=GitError(message=message, code=1)
            )
        return self._git.git_action(
            command, path=path, quiet=quiet, timeout=timeout, raw_output=raw_output
        )
