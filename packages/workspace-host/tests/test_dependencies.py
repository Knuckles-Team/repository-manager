"""The package depends on the reference tools and nothing else."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from glebe_connector import tools

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


# spec: RM-WORKSPACE-HOST-R001.3
def only_the_reference_tools_are_declared():
    dependencies = tomllib.loads(PYPROJECT.read_text())["project"]["dependencies"]
    names = {re.split(r"[\[<>=!~ ]", d, maxsplit=1)[0].lower() for d in dependencies}
    assert names == {
        "scion-sdk",
        "watchfiles",
        "pathspec",
        "pycrdt",
        "psutil",
        "defusedxml",
    }
    assert tools.ALLOWED == {"devcontainer", "rg"}
