"""Tests for canonical/runtime and portable-seed workspace projections."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

from repository_manager import workspace_manifest
from repository_manager.repository_manager import main
from repository_manager.workspace_manifest import (
    WorkspaceManifestError,
    project_portable_seed,
    select_repositories,
    synchronize_workspace_manifest,
)
from tests.portable_paths import native_abs

PRIVATE_WORKSPACE = native_abs("/srv/private-workspace")
MANIFEST = """\
name: Test Workspace
path: @@WORKSPACE@@
repositories:
  - url: https://example-git.example.invalid/root.git
  - url: https://github.com/Knuckles-Team/public.git
    description: public root
subdirectories:
  agent-packages:
    repositories:
      - url: https://github.com/Knuckles-Team/meristem.git
      - url: https://example-git.example.invalid/repository-manager.git
services:
  items:
    - name: arbora
      url: https://example-arbora.example.invalid/
      domain: example-arbora.example.invalid
      description: Private graph runtime
profiles:
  development:
    selectors: [core]
selectors:
  core:
    include: [meristem, repository-manager]
"""
MANIFEST = MANIFEST.replace("@@WORKSPACE@@", json.dumps(PRIVATE_WORKSPACE))


def _paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    source = tmp_path / "workspace.yml"
    runtime = tmp_path / "xdg" / "meristem" / "workspace.yml"
    seed = tmp_path / "package" / "workspace.yml"
    source.write_text(MANIFEST, encoding="utf-8")
    return source, runtime, seed


def test_packaged_seed_release_order_matches_dependency_publication_dag():
    """Keep release consumers behind the packages they resolve from PyPI."""

    seed = yaml.safe_load(
        workspace_manifest.default_packaged_seed_path().read_text(encoding="utf-8")
    )
    phases = seed["maintenance"]["phases"]

    assert [phase["phase"] for phase in phases] == list(range(1, 10))
    assert [phase.get("projects") for phase in phases[3:8]] == [
        ["meristem"],
        ["arbora-city", "arbora-ide"],
        ["overstory"],
        ["arbora"],
        ["universal-skills", "skill-graphs", "tuig", "axil", "understory"],
    ]
    assert "projects" not in phases[8]
    assert set().union(*phases) == {"name", "phase", "projects"}


def test_packaged_seed_routes_core_skills_and_connectors_under_arbora():
    """Keep the packaged seed aligned with the public workspace layout."""

    seed = yaml.safe_load(
        workspace_manifest.default_packaged_seed_path().read_text(encoding="utf-8")
    )
    all_repositories, _, _ = select_repositories(seed)
    connectors, _, _ = select_repositories(seed, selectors=("agent-connectors",))
    assert {
        "arbora/medulla",
        "arbora/scion-sdk",
        "arbora/meristem",
        "arbora/overstory",
        "arbora/tuig",
        "arbora/axil",
        "arbora/arbora",
        "arbora/skills/universal-skills",
        "arbora/skills/skill-graphs",
    } <= set(all_repositories)
    assert connectors
    assert all(repository.startswith("arbora/connectors/") for repository in connectors)


def test_realistic_manifest_projects_private_values_without_leaking_them(tmp_path):
    source, runtime, seed = _paths(tmp_path)

    report = synchronize_workspace_manifest(
        source,
        runtime_destination=runtime,
        seed_destination=seed,
        profile="development",
    )

    assert report.synchronized is True
    assert [item.action for item in report.destinations] == ["updated", "updated"]
    assert report.selected_repositories == (
        "agent-packages/meristem",
        "agent-packages/repository-manager",
    )
    assert runtime.read_bytes() == source.read_bytes()
    seed_data = yaml.safe_load(seed.read_text(encoding="utf-8"))
    assert seed_data == project_portable_seed(yaml.safe_load(MANIFEST))
    seed_text = seed.read_text(encoding="utf-8")
    assert "private-workspace" not in seed_text
    assert "example-git.example.invalid" not in seed_text
    assert "${REPOSITORY_MANAGER_WORKSPACE_ROOT}" in seed_text
    assert "${ARBORA_REPO_ORIGIN}" not in seed_text
    assert "${MERISTEM_SERVICE_DOMAIN_SUFFIX}" not in seed_text
    assert "services" not in seed_data


def test_manifest_check_and_dry_run_detect_drift_without_writing(tmp_path):
    source, runtime, seed = _paths(tmp_path)
    runtime.parent.mkdir(parents=True)
    runtime.write_text("stale: runtime\n", encoding="utf-8")

    checked = synchronize_workspace_manifest(
        source,
        runtime_destination=runtime,
        seed_destination=seed,
        check=True,
        profile="development",
    )

    assert checked.synchronized is False
    assert [item.action for item in checked.destinations] == ["drift", "drift"]
    assert runtime.read_text(encoding="utf-8") == "stale: runtime\n"
    assert not seed.exists()

    dry_run = synchronize_workspace_manifest(
        source,
        runtime_destination=runtime,
        seed_destination=seed,
        dry_run=True,
    )

    assert [item.action for item in dry_run.destinations] == [
        "would_update",
        "would_update",
    ]
    assert runtime.read_text(encoding="utf-8") == "stale: runtime\n"
    assert not seed.exists()


# spec: RM-RELEASE-R020
@pytest.mark.parametrize("dry_run", [False, True])
def test_a_sync_that_would_drop_a_section_of_the_seed_stops_and_names_it(
    tmp_path, dry_run
):
    source, runtime, seed = _paths(tmp_path)
    phases = (
        "maintenance:\n  phases:\n    - {name: One, phase: 1, projects: [public]}\n"
    )
    source.write_text(MANIFEST + phases, encoding="utf-8")
    synchronize_workspace_manifest(
        source, runtime_destination=runtime, seed_destination=seed
    )
    before = (runtime.read_bytes(), seed.read_bytes())
    source.write_text(MANIFEST, encoding="utf-8")

    with pytest.raises(WorkspaceManifestError, match="SECTION_LOST.* maintenance,"):
        synchronize_workspace_manifest(
            source,
            runtime_destination=runtime,
            seed_destination=seed,
            dry_run=dry_run,
        )

    assert (runtime.read_bytes(), seed.read_bytes()) == before
    checked = synchronize_workspace_manifest(
        source, runtime_destination=runtime, seed_destination=seed, check=True
    )
    assert [item.action for item in checked.destinations] == ["drift", "drift"]


def test_semantic_projection_check_ignores_seed_formatting_drift(tmp_path):
    source, runtime, seed = _paths(tmp_path)
    synchronize_workspace_manifest(
        source, runtime_destination=runtime, seed_destination=seed
    )
    seed.write_text(
        yaml.safe_dump(
            yaml.safe_load(seed.read_text(encoding="utf-8")), sort_keys=True
        ),
        encoding="utf-8",
    )

    checked = synchronize_workspace_manifest(
        source, runtime_destination=runtime, seed_destination=seed, check=True
    )

    assert checked.synchronized is True
    assert [item.action for item in checked.destinations] == ["unchanged", "unchanged"]


def test_runtime_projection_requires_and_repairs_exact_canonical_bytes(tmp_path):
    source, runtime, seed = _paths(tmp_path)
    synchronize_workspace_manifest(
        source, runtime_destination=runtime, seed_destination=seed
    )
    runtime.write_text(
        yaml.safe_dump(
            yaml.safe_load(runtime.read_text(encoding="utf-8")), sort_keys=True
        ),
        encoding="utf-8",
    )
    assert yaml.safe_load(runtime.read_text(encoding="utf-8")) == yaml.safe_load(
        source.read_text(encoding="utf-8")
    )
    assert runtime.read_bytes() != source.read_bytes()

    checked = synchronize_workspace_manifest(
        source, runtime_destination=runtime, seed_destination=seed, check=True
    )

    assert checked.synchronized is False
    assert [item.action for item in checked.destinations] == ["drift", "unchanged"]

    repaired = synchronize_workspace_manifest(
        source, runtime_destination=runtime, seed_destination=seed
    )

    assert [item.action for item in repaired.destinations] == ["updated", "unchanged"]
    assert runtime.read_bytes() == source.read_bytes()


def test_free_text_private_hosts_are_projected_and_rejected_by_seed_validator():
    data = yaml.safe_load(MANIFEST)
    data["repositories"][1]["description"] = (
        "Private domain example-ciso.arpa. at 10.0.0.42 or [fd00::42]."
    )

    portable = project_portable_seed(data)
    portable_text = yaml.safe_dump(portable)

    assert "example-ciso.arpa" not in portable_text
    assert "10.0.0.42" not in portable_text
    assert "fd00::42" not in portable_text
    assert "example-ciso.${MERISTEM_SERVICE_DOMAIN_SUFFIX}" in portable_text
    with pytest.raises(WorkspaceManifestError, match="machine-local endpoint"):
        workspace_manifest._validate_portable_seed(
            {"description": "Private domain example-ciso.arpa."}
        )


def test_validation_failure_never_writes_either_destination(tmp_path):
    source, runtime, seed = _paths(tmp_path)
    runtime.parent.mkdir(parents=True)
    seed.parent.mkdir(parents=True)
    runtime.write_text("old: runtime\n", encoding="utf-8")
    seed.write_text("old: seed\n", encoding="utf-8")
    source.write_text(f"{MANIFEST}cache_path: /outside-workspace\n", encoding="utf-8")

    with pytest.raises(WorkspaceManifestError, match="outside its workspace root"):
        synchronize_workspace_manifest(
            source, runtime_destination=runtime, seed_destination=seed
        )

    assert runtime.read_text(encoding="utf-8") == "old: runtime\n"
    assert seed.read_text(encoding="utf-8") == "old: seed\n"


def test_embedded_secret_never_writes_either_destination(tmp_path):
    source, runtime, seed = _paths(tmp_path)
    runtime.parent.mkdir(parents=True)
    seed.parent.mkdir(parents=True)
    runtime.write_text("old: runtime\n", encoding="utf-8")
    seed.write_text("old: seed\n", encoding="utf-8")
    source.write_text(f"{MANIFEST}password: must-not-package\n", encoding="utf-8")

    with pytest.raises(
        WorkspaceManifestError, match="must not contain embedded secrets"
    ):
        synchronize_workspace_manifest(
            source, runtime_destination=runtime, seed_destination=seed
        )

    assert runtime.read_text(encoding="utf-8") == "old: runtime\n"
    assert seed.read_text(encoding="utf-8") == "old: seed\n"


def test_manifest_sync_rejects_aliasing_and_symbolic_link_destinations(tmp_path):
    source, runtime, seed = _paths(tmp_path)

    with pytest.raises(WorkspaceManifestError, match="source must be distinct"):
        synchronize_workspace_manifest(
            source, runtime_destination=source, seed_destination=seed
        )
    with pytest.raises(WorkspaceManifestError, match="destinations must be distinct"):
        synchronize_workspace_manifest(
            source, runtime_destination=runtime, seed_destination=runtime
        )

    runtime.parent.mkdir(parents=True)
    runtime.symlink_to(source)
    with pytest.raises(WorkspaceManifestError, match="symbolic link"):
        synchronize_workspace_manifest(
            source, runtime_destination=runtime, seed_destination=seed
        )


def test_profile_and_selector_validation_is_visible_to_bootstrap(tmp_path):
    source, runtime, seed = _paths(tmp_path)
    data = yaml.safe_load(source.read_text(encoding="utf-8"))

    selected, profiles, selectors = select_repositories(
        data, profile="development", selectors=("core",)
    )

    assert selected == (
        "agent-packages/meristem",
        "agent-packages/repository-manager",
    )
    assert profiles == ("development",)
    assert selectors == ("core",)

    with pytest.raises(WorkspaceManifestError, match="Unknown workspace profile"):
        synchronize_workspace_manifest(
            source,
            runtime_destination=runtime,
            seed_destination=seed,
            check=True,
            profile="missing",
        )

    data["selectors"]["core"]["include"] = ["missing"]
    with pytest.raises(WorkspaceManifestError, match="unknown repository"):
        select_repositories(data)


def test_profiles_and_all_selectors_fail_closed_even_when_not_requested(tmp_path):
    source, runtime, seed = _paths(tmp_path)
    source.write_text(
        MANIFEST.replace("selectors: [core]", "selectors: [missing]"),
        encoding="utf-8",
    )

    with pytest.raises(WorkspaceManifestError, match="unknown selector"):
        synchronize_workspace_manifest(
            source, runtime_destination=runtime, seed_destination=seed, check=True
        )

    data = yaml.safe_load(MANIFEST)
    data["profiles"]["development"]["selectors"] = []
    with pytest.raises(WorkspaceManifestError, match="at least one selector"):
        select_repositories(data)


def test_selector_semantics_distinguish_empty_missing_and_ambiguous_references():
    data = yaml.safe_load(MANIFEST)
    data["selectors"] = {
        "empty": {"include": []},
        "everything_but_root": {"exclude": ["root"]},
        "nested": {"include": ["agent-packages/meristem"]},
    }
    data["profiles"] = {"development": {"selectors": ["empty", "nested"]}}

    selected, _, _ = select_repositories(data, selectors=("empty",))
    assert selected == ()
    selected, _, _ = select_repositories(data, selectors=("everything_but_root",))
    assert selected == (
        "public",
        "agent-packages/meristem",
        "agent-packages/repository-manager",
    )

    data["subdirectories"]["services"] = {
        "repositories": [{"url": "https://example.invalid/meristem.git"}]
    }
    data["selectors"]["nested"] = {"include": ["meristem"]}
    with pytest.raises(WorkspaceManifestError, match="ambiguous repository basename"):
        select_repositories(data, selectors=("nested",))


def test_selector_wildcards_cannot_hide_configuration_mistakes():
    data = yaml.safe_load(MANIFEST)
    data["selectors"]["core"]["include"] = ["*", "root"]

    with pytest.raises(WorkspaceManifestError, match="cannot combine"):
        select_repositories(data)


def test_manifest_sync_rolls_back_both_projections_when_second_replace_fails(
    tmp_path, monkeypatch
):
    source, runtime, seed = _paths(tmp_path)
    runtime.parent.mkdir(parents=True)
    seed.parent.mkdir(parents=True)
    runtime.write_text("old: runtime\n", encoding="utf-8")
    seed.write_text("name: old seed\n", encoding="utf-8")
    real_replace = workspace_manifest.os.replace
    calls = 0

    def fail_second_replace(source_path, destination_path):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("simulated second-projection failure")
        real_replace(source_path, destination_path)

    monkeypatch.setattr(workspace_manifest.os, "replace", fail_second_replace)

    with pytest.raises(WorkspaceManifestError, match="rolled back"):
        synchronize_workspace_manifest(
            source, runtime_destination=runtime, seed_destination=seed
        )

    assert runtime.read_text(encoding="utf-8") == "old: runtime\n"
    assert seed.read_text(encoding="utf-8") == "name: old seed\n"
    assert not list(tmp_path.rglob(".*.tmp"))


def test_manifest_gate_cli_requires_explicit_source_and_never_touches_defaults(
    tmp_path, monkeypatch, capsys
):
    source, runtime, seed = _paths(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "repository-manager",
            "--manifest-sync",
            "--manifest-source",
            str(source),
            "--manifest-runtime-destination",
            str(runtime),
            "--manifest-seed-destination",
            str(seed),
            "--manifest-dry-run",
        ],
    )

    main()

    assert '"synchronized": false' in capsys.readouterr().out
    assert not runtime.exists()
    assert not seed.exists()

    monkeypatch.setattr(
        sys, "argv", ["repository-manager", "--manifest-profile", "development"]
    )
    with pytest.raises(SystemExit, match="2"):
        main()
    assert "require --manifest-check or --manifest-sync" in capsys.readouterr().err


def test_default_workspace_yml_is_the_packaged_seed_and_lists_repositories(monkeypatch):
    """With no WORKSPACE_YML the default resolves to the packaged seed."""

    import importlib

    from repository_manager import repository_manager as rm

    monkeypatch.delenv("WORKSPACE_YML", raising=False)
    # importlib.reload re-executes the module and rebinds every top-level
    # name to a fresh object, while ``from ... import`` bindings made before
    # the reload still name the originals.  Restore the pre-reload objects
    # afterwards so the reload never leaks a second identity of the module's
    # names into the rest of the session.
    originals = dict(vars(rm))
    try:
        rm = importlib.reload(rm)
        assert (
            Path(rm.DEFAULT_WORKSPACE_YML)
            == workspace_manifest.default_packaged_seed_path()
        )
        seed = yaml.safe_load(
            Path(rm.DEFAULT_WORKSPACE_YML).read_text(encoding="utf-8")
        )
        repositories, _, _ = select_repositories(seed)
        assert len(repositories) > 100
        assert not [r for r in repositories if "homelab" in r]
    finally:
        vars(rm).update(originals)


# spec: RM-RELEASE-R020
def test_no_private_entry_can_enter_the_public_seed():
    """Only repositories on the public forge owner survive, and what pointed to others goes."""

    data = yaml.safe_load(MANIFEST)
    data["maintenance"] = {
        "phases": [
            {"phase": 1, "projects": ["meristem", "repository-manager"]},
            {"phase": 2, "projects": ["repository-manager"]},
        ]
    }
    data["selectors"]["private-only"] = {"include": ["repository-manager"]}
    data["profiles"]["private"] = {"selectors": ["private-only"]}
    data["graph"] = {"groups": [{"name": "p", "selectors": ["private-only"]}]}

    seed = project_portable_seed(data)

    assert [r["url"] for r in seed["repositories"]] == [
        "https://github.com/Knuckles-Team/public.git"
    ]
    assert seed["subdirectories"] == {
        "agent-packages": {
            "repositories": [{"url": "https://github.com/Knuckles-Team/meristem.git"}]
        }
    }
    assert seed["selectors"] == {"core": {"include": ["meristem"]}}
    assert list(seed["profiles"]) == ["development"]
    assert [p["projects"] for p in seed["maintenance"]["phases"]] == [["meristem"]]
    assert seed["graph"]["groups"] == []
    assert "services" not in seed
    text = yaml.safe_dump(seed)
    assert "example.invalid" not in text
    assert "repository-manager" not in text


# spec: RM-RELEASE-R020
def test_a_directory_left_empty_by_the_projection_is_dropped():
    data = yaml.safe_load(MANIFEST)
    data["subdirectories"]["homelab"] = {
        "repositories": [{"url": "https://example-git.example.invalid/plans.git"}]
    }

    assert "homelab" not in project_portable_seed(data)["subdirectories"]
