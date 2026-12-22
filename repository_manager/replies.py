"""The answer models of the read tools: what each read really returns."""

from __future__ import annotations

from typing import Any, TypedDict

from pydantic import BaseModel, ConfigDict


class WorkspaceProject(TypedDict):
    """One repository of the loaded workspace manifest."""

    name: str
    url: str
    path: str
    cloned: bool


class WorkspaceProjects(TypedDict):
    """The repositories of the loaded workspace manifest."""

    workspace: str
    count: int
    projects: list[WorkspaceProject]


class WorkspaceBranches(TypedDict):
    """The checked-out branch per project, by project name."""

    count: int
    branches: dict[str, str]


class PackagedSkill(TypedDict):
    """One packaged skill directory."""

    name: str
    path: str


class PackagedSkills(TypedDict):
    """The building and documentation skills this installation carries."""

    count: int
    skills: list[PackagedSkill]


class FleetEvidence(TypedDict, total=False):
    """The admission of one fleet evidence reference, or its refusal."""

    status: str
    stage_id: str
    fleet_binding_digest: str
    error: str


class JobStatus(TypedDict, total=False):
    """One background job, or the roll-up of all jobs when no id is given."""

    job_id: str
    status: str
    action: str
    message: str
    submitted_at: str | None
    heartbeat_at: str | None
    started_at: str | None
    completed_at: str | None
    outcome: str
    error: Any
    failures: list[str]
    result: str
    summary: Any
    report_final_path: str
    current_phase: str
    progress: Any
    phases: dict[str, Any]
    counts: dict[str, int]
    failed_projects: list[str]
    failed_projects_csv: str
    failed_details: dict[str, Any]
    active_projects: list[str]
    completed_projects: list[str]
    remaining_projects: list[str]
    running_projects: list[str]
    jobs: dict[str, Any]


class QueueGate(BaseModel):
    """One declared gate of a repository's merge queue."""

    model_config = ConfigDict(extra="forbid")

    name: str
    command: list[str]
    tier: str
    timeout: int
    baseline_timeout: int
    compare: str
    when_changed: list[str]
    on_timeout: str
    runs_precommit: bool


class QueueConfigReport(BaseModel):
    """The gate declaration that governs one repository, or why there is none."""

    model_config = ConfigDict(extra="forbid")

    ok: bool = True
    error: str = ""
    repo: str = ""
    source: str = ""
    base: str = ""
    batch_size: int = 0
    gates: list[QueueGate] = []
    generated_files: list[str] = []
    regenerate: list[list[str]] = []
    environment: str = ""
