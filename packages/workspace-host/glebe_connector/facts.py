"""Workspace facts: the allow-listed record the engine receives for each workspace."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict
from scion_sdk.ingest.source_metadata import source_meta

from glebe_connector.models import SCHEMA_VERSION, State, Trust, Workspace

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

#: The read a service principal calls; the human read ``workspace_list`` is not an ingest source.
FACTS_TOOL = "workspace_facts"


class WorkspaceFact(BaseModel):
    """The nine allow-listed fields a service principal may read; nothing else."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    repository: str
    branch: str
    location: str
    principal: str
    state: State
    trust: Trust
    updated_at: str
    rev: int
    schema_version: int = SCHEMA_VERSION


def workspace_fact(record: Workspace) -> dict[str, Any]:
    """The fact of one workspace: exactly the allow-listed fields, enums as their values."""
    data = record.model_dump(mode="json", include=set(FACT_FIELDS))
    return {name: data[name] for name in FACT_FIELDS}


def workspace_source() -> dict[str, Any]:
    """The ``meta`` that declares ``workspace_facts`` as the ingest source of the facts."""
    return source_meta(
        tool=FACTS_TOOL,
        source_id="workspace-host",
        record_type=ENGINE_KIND,
        id_field="id",
        ontology_class=ENGINE_KIND,
        fields={name: name for name in FACT_FIELDS if name != "id"},
        cursor_field="rev",
    )
