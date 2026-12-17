"""The external reference tools the host may start itself."""

from __future__ import annotations

import shutil
from collections.abc import Mapping

from glebe_connector.errors import ENVIRONMENT_UNRESOLVED, Refusal

#: The reference container command line tool and the standard search tool.
ALLOWED = {"devcontainer", "rg"}


def executable(name: str, env: Mapping[str, str]) -> str:
    """The path of an allowed tool on the host ``PATH``.

    Raises:
        Refusal: ``ENVIRONMENT_UNRESOLVED`` when the tool is not admitted or not installed.
    """
    if name not in ALLOWED:
        raise Refusal(ENVIRONMENT_UNRESOLVED, f"{name} is not an admitted tool")
    found = shutil.which(name, path=env.get("PATH"))
    if found is None:
        raise Refusal(ENVIRONMENT_UNRESOLVED, f"{name} is not installed on the host")
    return found
