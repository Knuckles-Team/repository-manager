"""The state machines the ontology pack declares."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import glebe_connector
from rdflib import RDFS, Graph, Namespace
from rdflib.term import Node


def declared(machine: str) -> tuple[set[str], set[tuple[str, str, str]]]:
    """The stored states and the ``(from, event, to)`` edges the ontology pack declares."""
    core = Namespace("https://knuckles-team.github.io/ontology/core#")
    pack = Namespace(
        "https://knuckles-team.github.io/ontology/connector/glebe-connector#"
    )
    graph = Graph().parse(
        Path(glebe_connector.__file__).parent / "ontology" / "workspace.ttl"
    )
    node = pack[machine]
    stored = {
        s: str(graph.value(s, core.storedForm))
        for s in graph.objects(node, core.hasState)
    }
    edges = set()
    for edge in graph.subjects(core.fromState, None):
        source = graph.value(edge, core.fromState)
        if source in stored:
            event = str(
                graph.value(graph.value(edge, core.firedBy), RDFS.label)
            ).rsplit(" ", 1)[1]
            edges.add(
                (
                    stored[source],
                    event,
                    stored[cast(Node, graph.value(edge, core.toState))],
                )
            )
    return set(stored.values()), edges
