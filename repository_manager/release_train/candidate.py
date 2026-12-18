"""The train drives the per-package candidate machine through its CLI and never repeats it (PIPE-RELEASE-R035.1).

``pipelines-hook release-state show|advance --record R --event E`` is the interface: it prints
``release-state: <STATE>`` or ``release-state: REFUSED <CODE>: <text>`` with exit 1, and a refusal leaves the record
untouched. The train sends ``begin_publish`` and ``interrupt`` only for a publication it runs itself; a publisher that
fires its own events (the cluster job) is observed through the record state instead.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

from repository_manager.release_train.refusal import Refusal

Run = Callable[..., "subprocess.CompletedProcess[str]"]


def record_state(record: Path) -> str | None:
    """The candidate record's state, or ``None`` when there is no readable record."""
    try:
        state = json.loads(record.read_text(encoding="utf-8")).get("state")
    except (OSError, ValueError, AttributeError):
        return None
    return state if isinstance(state, str) else None


def advance(
    record: Path,
    event: str,
    *,
    evidence: Path | None = None,
    files: Sequence[Path] = (),
    signer: str = "",
    reason: str = "",
    hook: Sequence[str] = ("pipelines-hook",),
    run: Run = subprocess.run,
) -> str:
    """Send one event to the candidate machine; a refusal of the machine is ``CANDIDATE_REFUSED``."""
    argv = [
        *hook,
        "release-state",
        "advance",
        "--record",
        str(record),
        "--event",
        event,
    ]
    if evidence:
        argv += ["--evidence", str(evidence)]
    if signer:
        argv += ["--signer", signer]
    if reason:
        argv += ["--reason", reason]
    argv += [str(f) for f in files]
    result = run(argv, capture_output=True, text=True, check=False)  # nosec B603 -- fixed argv, no shell
    line = (result.stdout or result.stderr).strip().splitlines()[-1:] or [""]
    if result.returncode:
        raise Refusal("CANDIDATE_REFUSED", line[0])
    return line[0].removeprefix("release-state:").strip()
