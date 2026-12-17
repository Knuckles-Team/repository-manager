"""Doubles for the ingest contract check."""

from __future__ import annotations

from scion_sdk.ingest import contract, model


class AcceptedTransport:
    """A transport whose engine accepted one digest."""

    def __init__(self, digest: str) -> None:
        self.digest = digest

    async def accepted_contract(self, connector: str):
        return contract.AcceptedContract(digest=self.digest)


def binding(digest: str) -> model.IngestBinding:
    return model.IngestBinding(
        connector="glebe-connector",
        stream="workspace-host",
        contract_iri="contract:glebe-connector",
        contract_digest=digest,
    )
