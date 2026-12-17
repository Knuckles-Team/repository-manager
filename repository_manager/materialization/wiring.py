"""Production wiring and the one request core for the materialization adapters.

RM-MATERIALIZE-R001's two adapters -- the CLI verb ``run_materialize_cli`` and
the MCP tool ``rm_proposal_materialize`` -- marshal their arguments into
:func:`run_materialize` here and drive
:class:`~repository_manager.materialization.service.MaterializationService`
through :func:`build_service`, so neither adapter holds a composition that can
drift from the other.

The merge-queue port is the one real adapter
(:class:`~repository_manager.materialization.ports.GitMergeQueueAdapter`).
The approval authority and the receipt store have NO production
implementation anywhere in this repository or its dependency closure -- the
blocker recorded in ``tests/materialization/fakes.py``'s module docstring.
Until the external service that owns approval facts and receipt delivery is
named, the default ports below fail closed: every call raises the matching
``*Unavailable`` error, so the service answers with a PENDING
``UNCERTAIN_DELIVERY`` receipt (RM-MATERIALIZE-R007) rather than committing
anything an unwired authority merely "approved".
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, TypeVar

from pydantic import BaseModel

from repository_manager.development.serialization import deserialize_contract
from repository_manager.materialization.models import (
    ApprovalProof,
    ChangeProposal,
    MaterializationReceipt,
)
from repository_manager.materialization.ports import (
    ApprovalAuthority,
    ApprovalAuthorityUnavailable,
    ApprovalVerdict,
    GitMergeQueueAdapter,
    MaterializationReceiptStore,
    MergeQueuePort,
    ReceiptStoreUnavailable,
)
from repository_manager.materialization.service import MaterializationService
from repository_manager.worktree import WorktreeManager

__all__ = [
    "UnwiredApprovalAuthority",
    "UnwiredReceiptStore",
    "build_service",
    "run_materialize",
]


class UnwiredApprovalAuthority:
    """The fail-closed default :class:`ApprovalAuthority` (blocker, not a guess).

    No production implementation of the approval port exists yet; a call
    therefore reports the dependency unavailable instead of vouching for a
    signature nobody can verify.
    """

    def verify(
        self,
        proposal: ChangeProposal,
        approval: ApprovalProof,
        *,
        now: Any,
    ) -> ApprovalVerdict:
        del proposal, approval, now
        raise ApprovalAuthorityUnavailable(
            "no production approval authority is wired: the external service "
            "that owns approval facts is not named yet (see the blocker "
            "recorded in tests/materialization/fakes.py)"
        )


class UnwiredReceiptStore:
    """The fail-closed default :class:`MaterializationReceiptStore`."""

    def get(self, idempotency_key: str) -> MaterializationReceipt | None:
        del idempotency_key
        raise ReceiptStoreUnavailable(
            "no production receipt store is wired: receipt delivery has no "
            "named backing service yet (see the blocker recorded in "
            "tests/materialization/fakes.py)"
        )

    def put(self, idempotency_key: str, receipt: MaterializationReceipt) -> None:
        del idempotency_key, receipt
        raise ReceiptStoreUnavailable(
            "no production receipt store is wired: receipt delivery has no "
            "named backing service yet (see the blocker recorded in "
            "tests/materialization/fakes.py)"
        )


def build_service(
    git: Any,
    *,
    approval_authority: ApprovalAuthority | None = None,
    receipt_store: MaterializationReceiptStore | None = None,
    queue: MergeQueuePort | None = None,
    gate: Any = None,
) -> MaterializationService:
    """Compose the service the adapters serve; ports injected or fail-closed."""
    return MaterializationService(
        worktrees=WorktreeManager(git),
        approval_authority=(
            approval_authority
            if approval_authority is not None
            else UnwiredApprovalAuthority()
        ),
        receipt_store=(
            receipt_store if receipt_store is not None else UnwiredReceiptStore()
        ),
        queue=queue if queue is not None else GitMergeQueueAdapter(),
        gate=gate,
    )


_ContractT = TypeVar("_ContractT", bound=BaseModel)


def _validate_contract(model: type[_ContractT], value: Any, name: str) -> _ContractT:
    """One typed contract from JSON text or a JSON-derived mapping.

    The models are strict and frozen, so a mapping (MCP arguments, a parsed
    request file) re-enters through JSON -- the same boundary
    ``deserialize_contract`` uses for canonical contract text.
    """
    if isinstance(value, (str, bytes, bytearray)):
        return deserialize_contract(model, value)
    if isinstance(value, Mapping):
        try:
            encoded = json.dumps(value)
        except TypeError as exc:
            raise ValueError(f"{name} is not JSON-serializable: {exc}") from exc
        return model.model_validate_json(encoded)
    raise ValueError(f"{name} must be contract JSON text or a JSON object")


def run_materialize(
    document: Mapping[str, Any],
    *,
    service: MaterializationService | None = None,
    git: Any = None,
) -> MaterializationReceipt:
    """Validate one request document and drive the service.

    The document carries ``proposal`` (``ChangeProposal/v1``), ``approval``
    (``ApprovalProof/v1``) and an optional ``idempotency_key``. Every invalid
    document is a :class:`ValueError`; a valid one ALWAYS answers with a
    receipt -- QUEUED when the queue accepted the candidate, REFUSED when the
    request itself was refused, PENDING when a dependency was unavailable
    (RM-MATERIALIZE-R007).
    """
    if not isinstance(document, Mapping):
        raise ValueError("the materialization request must be a JSON object")
    proposal = _validate_contract(ChangeProposal, document.get("proposal"), "proposal")
    approval = _validate_contract(ApprovalProof, document.get("approval"), "approval")
    if service is None:
        if git is None:
            raise ValueError(
                "materialization needs a service or a git instance to build one"
            )
        service = build_service(git)
    key = document.get("idempotency_key")
    return service.materialize(
        proposal,
        approval,
        idempotency_key=str(key) if key else None,
    )
