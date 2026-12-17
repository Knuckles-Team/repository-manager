"""The manager never imports the workspace host."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
WALKER = REPOSITORY / "packages" / "workspace-host" / "tests" / "support" / "imports.py"


@pytest.mark.spec("RM-WORKSPACE-HOST-R010.3")
def test_the_manager_imports_nothing_from_the_host():
    # The walker is the one the host test uses; it is read from the test tree and
    # belongs to neither package.
    spec = importlib.util.spec_from_file_location("host_import_walker", WALKER)
    assert spec is not None and spec.loader is not None
    walker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(walker)
    assert walker.offenders(REPOSITORY / "repository_manager", "glebe_connector") == []
    # the walker finds a crossing when there is one
    sample = REPOSITORY / "packages" / "workspace-host" / "glebe_connector"
    assert walker.offenders(sample, "scion_sdk") != []
