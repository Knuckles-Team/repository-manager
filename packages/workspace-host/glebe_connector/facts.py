"""Workspace facts: the allow-listed record the engine receives for each workspace."""

from __future__ import annotations

from typing import Any

from scion_sdk.ingest.source_metadata import source_meta

from glebe_connector.models import Workspace

#: The nine fields of a fact. A new field of the record never reaches the engine by default.
FACT_FIELDS = (
    "id",
    "repository",
    "branch",
    "location",
    "principal",
    "state",
    "trust",
    "updated_at",
    "rev",
)

#: The engine kind a workspace record maps onto.
ENGINE_KIND = "Workspace"


def workspace_fact(record: Workspace) -> dict[str, Any]:
    """The fact of one workspace: exactly the allow-listed fields, enums as their values."""
    data = record.model_dump(mode="json", include=set(FACT_FIELDS))
    return {name: data[name] for name in FACT_FIELDS}


def workspace_source() -> dict[str, Any]:
    """The ``meta`` that declares ``workspace_list`` as the ingest source of the facts."""
    return source_meta(
        source_id="workspace-host",
        record_type=ENGINE_KIND,
        id_field="id",
        ontology_class=ENGINE_KIND,
        fields={name: name for name in FACT_FIELDS if name != "id"},
        cursor_field="rev",
    )
