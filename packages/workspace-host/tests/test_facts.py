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
    assert source["tools"] == ["workspace_facts"]
    assert source["record_type"] == facts.ENGINE_KIND == "Workspace"
    assert source["id_field"] == "id" and source["cursor_field"] == "rev"
    with hosts.serving():
        records = [r.model_dump() for r in api.facts()]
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
    machine_terms = [
        f"{name}{kind}"
        for name in ("Workspace", "Trust", "Terminal", "Task", "Relay")
        for kind in ("State", "TerminalState", "Transition", "Event", "Guard")
    ]
    assert sorted(declared) == sorted(
        ["WorkspaceHost", "hostsWorkspace", *machine_terms]
    )
    assert len(
        re.findall(
            r"rdfs:subClassOf core:(?:State|TerminalState|Transition|TransitionEvent|TransitionGuard)",
            text,
        )
    ) == len(machine_terms)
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


# spec: RM-WORKSPACE-HOST-R009.2
def the_service_read_returns_only_the_allow_list_for_its_tenant(api, workspace, host):
    services, _ = host
    stored = services.workspaces.get(workspace.id, hosts.TENANT)
    with hosts.serving():
        (record,) = api.facts()
    shown = record.model_dump()
    assert set(shown) == set(facts.FACT_FIELDS) | {"schema_version"}
    blob = json.dumps(shown)
    assert stored.root not in blob and stored.fence_token not in blob
    assert stored.checkout_id not in blob and "secret_refs" not in blob
    assert shown["principal"] == "alice" and shown["state"] == "Ready"
    # a service of another tenant is refused as if no workspace existed
    with hosts.serving("tenant-b"):
        assert hosts.refusal_code(api.facts) == "WORKSPACE_NOT_FOUND"
    # the human list stays human-only, and a human cannot use the service read
    with hosts.serving():
        assert hosts.refusal_code(api.list) == "WORKSPACE_FORBIDDEN"
    with hosts.acting():
        assert hosts.refusal_code(api.facts) == "WORKSPACE_FORBIDDEN"


# spec: RM-WORKSPACE-HOST-R009.4
def the_pack_holds_each_state_and_event_of_each_machine_and_no_other():
    from glebe_connector import trust as trust_module
    from glebe_connector.lifecycle import EDGES as WORKSPACE_EDGES
    from glebe_connector.processes import machines, relay_machine, task_machine
    from support import ontology

    tables = {
        "WorkspaceMachine": {
            (s.value, e.value, t.value) for (s, e), t in WORKSPACE_EDGES.items()
        },
        "TrustMachine": {
            (s.value, e.value, t.value)
            for (s, e), t in trust_module.TRUST_EDGES.items()
        },
        "TerminalMachine": {
            (s.value, e.value, t.value) for (s, e), t in machines.EDGES.items()
        },
        "TaskMachine": {
            (s.value, e.value, t.value) for (s, e), t in task_machine.EDGES.items()
        },
        "RelayMachine": {
            (s.value, e.value, t.value) for (s, e), t in relay_machine.EDGES.items()
        },
    }
    for machine, edges in tables.items():
        states, declared_edges = ontology.declared(machine)
        assert declared_edges == edges, machine
        assert states == {s for s, _, _ in edges} | {t for _, _, t in edges}, machine


# spec: RM-WORKSPACE-HOST-R009.4
def a_fact_state_is_a_pack_individual(api, workspace):
    from glebe_connector.models import State
    from support import ontology

    states, _ = ontology.declared("WorkspaceMachine")
    assert states == {state.value for state in State}
    with hosts.serving():
        assert {fact.state.value for fact in api.facts()} <= states
