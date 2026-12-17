"""Materialization CLI adapter (RM-MATERIALIZE-R001).

``--materialize`` is the planned CLI verb of the row: it reads one JSON
request document and drives
:class:`~repository_manager.materialization.service.MaterializationService`
through :func:`repository_manager.materialization.wiring.run_materialize` --
the same core the ``rm_proposal_materialize`` MCP tool marshals onto, so neither
surface holds logic the other can drift from.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def run_materialize_cli(args: Any, *, service: Any = None) -> int:
    """Marshal the ``--materialize`` flag onto the shared request core.

    ``args.materialize`` is the path of a JSON document carrying ``proposal``
    (``ChangeProposal/v1``), ``approval`` (``ApprovalProof/v1``) and an
    optional ``idempotency_key``. The receipt is printed as JSON; exit 0 means
    the receipt came back QUEUED or PENDING (nothing about the request was
    refused -- a PENDING receipt is an unavailable dependency, never a
    silent completion), exit 1 means the request was refused or unreadable.
    """
    from repository_manager.materialization.models import MaterializationState
    from repository_manager.materialization.wiring import run_materialize

    path = Path(str(args.materialize)).expanduser()
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(
            json.dumps({"refused": f"cannot read the materialization request: {exc}"})
        )
        return 1
    try:
        if service is not None:
            receipt = run_materialize(document, service=service)
        else:
            from repository_manager.cli_commands.context import runtime_from_module

            receipt = run_materialize(
                document,
                git=runtime_from_module().git_factory(getattr(args, "repo_path", None)),
            )
    except ValueError as exc:
        print(
            json.dumps(
                {
                    "refused": "the materialization request is invalid",
                    "detail": str(exc),
                }
            )
        )
        return 1
    print(json.dumps(receipt.model_dump(mode="json"), default=str, indent=2))
    return 1 if receipt.state is MaterializationState.REFUSED else 0
