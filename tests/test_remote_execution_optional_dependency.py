"""RMDD-15: the optional ``tunnel-manager`` dependency must never break the
base install.

RMDD-14's ``tunnel_manager.remote_execution`` seam exists only on
tunnel-manager's own unmerged integration branch and predates every published
PyPI release, so ``repository-manager`` cannot declare a resolvable
dependency on it yet (see ``repository_manager/remote_execution/README.md``,
"Optional dependency: tunnel-manager is required but not yet applied"). These
tests prove the package degrades honestly -- ``import
repository_manager.remote_execution`` must succeed with zero new hard
dependency, and only an actual attempt to build/run a remote dispatch must
raise a clear, named error.

Before the fix in this lane, ``import repository_manager.remote_execution``
raised a bare ``ModuleNotFoundError: No module named 'tunnel_manager'`` three
frames deep inside ``executor.py`` -- reproduced verbatim in the lane handoff.
"""

from __future__ import annotations

import subprocess
import sys

from tests.subprocess_env import base_install_env


def _clean_env() -> dict[str, str]:
    """A subprocess environment with no inherited ``PYTHONPATH``.

    This test's whole point is proving what the *base install* sees, so it
    must not depend on whether the outer test run happens to have a
    tunnel-manager checkout on ``PYTHONPATH`` (e.g. the way the tunnel-manager
    dependent tests in this suite are exercised -- see
    ``test_remote_execution_executor.py``'s module docstring).  Explicitly
    strip it rather than relying on the invoking shell's environment.
    """

    return base_install_env()


def test_base_import_succeeds_without_tunnel_manager() -> None:
    """The package must import cleanly without the RMDD-14 ``remote_execution`` seam.

    Run in a fresh subprocess so an already-imported ``tunnel_manager`` (e.g.
    from a sibling test module that opts into the optional dependency) cannot
    mask a regression here.

    Asserts ``tunnel_manager.remote_execution`` specifically, not bare
    ``tunnel_manager``: some environments have the *published* tunnel-manager
    package installed (for other packages' needs) without RMDD-14's seam,
    which predates every release and lives only on its unmerged integration
    branch (see this module's docstring and ``remote_execution/README.md``).
    Resolving ``tunnel_manager.connection_security`` during that guarded
    import legitimately touches the parent ``tunnel_manager`` package before
    failing on the missing submodule -- that is the honest degradation this
    test exists to prove, not a regression. The actual contract under test
    is narrower: the RMDD-14 seam itself was never successfully imported.
    """

    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['tunnel_manager'] = None; "
            "import repository_manager.remote_execution as m; "
            "assert 'tunnel_manager.remote_execution' not in sys.modules; "
            "print('OK', sorted(m.__all__))",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        env=_clean_env(),
    )
    assert completed.returncode == 0, completed.stderr
    assert "OK" in completed.stdout
    assert "tunnel_manager.remote_execution" not in completed.stderr


def test_registry_module_imports_without_tunnel_manager() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import repository_manager.remote_execution.registry; print('OK')",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        env=_clean_env(),
    )
    assert completed.returncode == 0, completed.stderr


def test_constructing_remote_worker_executor_without_tunnel_manager_refuses() -> None:
    """Run in a fresh process with ``tunnel_manager`` made unimportable, so no
    sibling test that imported it can change the outcome."""

    script = (
        "import sys; sys.modules['tunnel_manager'] = None\n"
        "from repository_manager.remote_execution.executor import (\n"
        "    RemoteExecutionUnavailableError, RemoteWorkerExecutor)\n"
        "try:\n"
        "    RemoteWorkerExecutor(target=object(), actor=None, port=object())\n"
        "except RemoteExecutionUnavailableError as exc:\n"
        "    assert 'tunnel-manager' in str(exc)\n"
        "    assert isinstance(exc.__cause__, ImportError)\n"
        "    print('REFUSED')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        env=_clean_env(),
    )
    assert completed.returncode == 0, completed.stderr
    assert "REFUSED" in completed.stdout
