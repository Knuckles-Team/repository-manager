"""Workspace facts: the ingest source, the allow-listed record and the ontology pack."""

from __future__ import annotations

import asyncio
import json
import re
from importlib import resources
from pathlib import Path

import glebe_connector
from glebe_connector import facts
from scion_sdk.ingest import contract, errors
from support import facts_support, hosts, served

PACK = Path(glebe_connector.__file__).parent / "ontology" / "workspace.ttl"
CORE = "https://knuckles-team.github.io/ontology/core#"


# spec: RM-WORKSPACE-HOST-R009.2
def workspace_facts_are_ingested_under_the_accepted_contract(api, workspace):
    declared = json.loads(served.read_resource("connector://resources"))
    (source,) = [s for s in declared["sources"] if s["source_id"] == "workspace-host"]
    assert source["tools"] == ["workspace_list"]
    assert source["record_type"] == facts.ENGINE_KIND == "Workspace"
    assert source["id_field"] == "id" and source["cursor_field"] == "rev"
    with hosts.acting():
        records = [facts.workspace_fact(w) for w in api.list()]
    assert [r["id"] for r in records] == [workspace.id]
    asyncio.run(
        contract.require_accepted(
            facts_support.AcceptedTransport("d1"), facts_support.binding("d1")
        )
    )
    try:
        asyncio.run(
            contract.require_accepted(
                facts_support.AcceptedTransport("d0"), facts_support.binding("d1")
            )
        )
    except errors.ContractNotAcceptedError as refusal:
        assert "contract_not_accepted" in str(refusal)
    else:
        raise AssertionError("a digest the engine did not accept must refuse")


# spec: RM-WORKSPACE-HOST-R009.2
def a_fact_holds_only_the_allow_listed_fields(workspace, host):
    services, _ = host
    stored = services.workspaces.get(workspace.id, hosts.TENANT)
    fact = facts.workspace_fact(stored)
    assert tuple(fact) == facts.FACT_FIELDS and len(fact) == 9
    assert fact["state"] == "Ready" and fact["trust"] == "Untrusted"
    blob = json.dumps(fact)
    assert stored.root not in blob and stored.fence_token not in blob
    assert stored.checkout_id not in blob
    assert set(fact).isdisjoint({"root", "fence_token", "checkout_id", "secret_refs"})


# spec: RM-WORKSPACE-HOST-R009.2
def the_pack_extends_core_and_redeclares_nothing():
    text = PACK.read_text()
    assert "owl:imports" not in text
    declared = re.findall(r"^:(\w+) a owl:(?:Class|ObjectProperty)", text, re.M)
    assert sorted(declared) == ["WorkspaceHost", "hostsWorkspace"]
    assert re.search(
        r":WorkspaceHost a owl:Class ;\s+rdfs:subClassOf core:Server", text
    )
    assert re.search(
        r":hostsWorkspace a owl:ObjectProperty ;\s+rdfs:subPropertyOf core:contains",
        text,
    )
    core_text = (
        resources.files("medulla") / "ontology" / "core-foundation-v1.ttl"
    ).read_text()
    core_terms = set(re.findall(r"^:(\w+) a owl:", core_text, re.M))
    assert core_terms.isdisjoint(declared)
    assert f"@prefix core: <{CORE}>" in text
