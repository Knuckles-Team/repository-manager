"""Keep source validation independent from tag-authorized publication."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.spec("RM-RELEASE-R008")


def workflow(name):
    """Read workflow event names without YAML 1.1's boolean 'on' coercion."""
    return yaml.load(
        (ROOT / ".github" / "workflows" / name).read_text(),
        Loader=yaml.BaseLoader,
    )


def shared_pipeline_callers(names):
    """The workflow files whose jobs call the shared publication pipeline."""
    shared_pipeline = (
        "Knuckles-Team/pipelines/.github/workflows/connector_pipeline.yml@main"
    )
    return {
        name
        for name in sorted(names)
        if any(
            job.get("uses") == shared_pipeline
            for job in workflow(name).get("jobs", {}).values()
        )
    }


def test_source_ci_still_validates_main_and_pull_requests():
    connector = workflow("connector.yml")
    events = connector["on"]
    assert events["pull_request"]["branches"] == ["main"]
    assert events["push"]["branches"] == ["main"]
    # Publication is routed by the shared pipeline only for pushed v-prefixed tags.
    assert events["push"]["tags"] == ["v*"]
    assert connector["jobs"]["pipeline"]["uses"] == (
        "Knuckles-Team/pipelines/.github/workflows/connector_pipeline.yml@main"
    )


def test_connector_workflow_is_the_only_source_ci_caller():
    names = {p.name for p in (ROOT / ".github" / "workflows").glob("*.yml")}
    # The declared inventory: beside connector.yml only windows-ci.yml and the
    # dedicated cargo-gate.yml test workflow exist. A new workflow file must
    # extend this set and the RM-RELEASE-R008 row on purpose.
    assert names - {"windows-ci.yml", "cargo-gate.yml"} == {"connector.yml"}
    # Strengthened beyond the file list: whatever its name, connector.yml
    # stays the only workflow that calls the shared publication pipeline.
    assert shared_pipeline_callers(names) == {"connector.yml"}
