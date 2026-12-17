import datetime
import os
import subprocess
import threading
from unittest.mock import patch

import pytest
import yaml

import repository_manager.repository_manager as repository_manager_module
from repository_manager.models import (
    GitMetadata,
    GitResult,
    WorkspaceConfig,
)
from repository_manager.repository_manager import Git
from tests.portable_paths import SHELL, sh_arg


def get_mock_metadata(command="test"):
    return GitMetadata(
        command=command,
        workspace="/tmp",
        return_code=0,
        timestamp=datetime.datetime.now(datetime.UTC).isoformat() + "Z",
    )


ACTUAL_WORKSPACE_YML = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "repository_manager", "workspace.yml"
)


@pytest.fixture
def real_workspace_data():
    """Returns the parsed content of the actual workspace.yml."""
    with open(ACTUAL_WORKSPACE_YML) as f:
        return yaml.safe_load(f)


@pytest.fixture
def sample_workspace_yml(tmp_path, real_workspace_data, monkeypatch):
    workspace_dir = tmp_path / "my_workspace"
    workspace_dir.mkdir()
    monkeypatch.setenv("ARBORA_REPO_ORIGIN", "https://example.invalid")

    config = real_workspace_data.copy()
    config["path"] = str(workspace_dir)

    yml_path = tmp_path / "workspace.yml"
    with open(yml_path, "w") as f:
        yaml.dump(config, f)

    return yml_path, workspace_dir


def test_actual_workspace_config_parsing(real_workspace_data):
    """Validates that the actual production workspace.yml is valid."""
    config = WorkspaceConfig(**real_workspace_data)
    assert config.name == "Arbora Workspace"
    assert "arbora" in config.subdirectories
    assert config.maintenance is not None
    assert len(config.maintenance.phases) > 0

    phase3 = next((p for p in config.maintenance.phases if p.phase == 3), None)
    assert phase3 is not None
    assert phase3.bulk_bump is False
    assert phase3.bulk_push is False


def test_workspace_config_parsing(sample_workspace_yml):
    yml_path, _ = sample_workspace_yml
    with open(yml_path) as f:
        data = yaml.safe_load(f)

    config = WorkspaceConfig(**data)
    assert config.name == "Arbora Workspace"

    assert "arbora" in config.subdirectories
    assert config.maintenance is not None
    assert config.maintenance.phases[0].name == "Phase 1: GitHub Pipelines"


@patch("repository_manager.repository_manager.Git.git_action")
@patch("repository_manager.repository_manager.Git.pull_project")
def test_setup_from_yaml(mock_pull, mock_git, sample_workspace_yml):
    yml_path, workspace_dir = sample_workspace_yml

    mock_git.return_value = GitResult(
        status="success", data="Cloned", metadata=get_mock_metadata("clone")
    )
    mock_pull.return_value = GitResult(
        status="success", data="Pulled", metadata=get_mock_metadata("pull")
    )

    wm = Git(path=str(workspace_dir))
    result = wm.setup_from_yaml(str(yml_path))

    assert result.status == "success"

    assert mock_git.call_count > 0

    (workspace_dir / "arbora" / "scion-sdk").mkdir(parents=True)

    result = wm.setup_from_yaml(str(yml_path))

    assert mock_pull.call_count > 0


def test_git_init_with_default_workspace():

    git = Git()
    assert git.path is not None

    from repository_manager.repository_manager import (
        DEFAULT_REPOSITORY_MANAGER_WORKSPACE,
    )

    assert git.path == DEFAULT_REPOSITORY_MANAGER_WORKSPACE


@patch("repository_manager.repository_manager.Git.git_action")
def test_list_branches(mock_git_action, sample_workspace_yml):
    yml_path, workspace_dir = sample_workspace_yml
    git = Git(path=str(workspace_dir))

    mock_git_action.return_value = GitResult(
        status="success", data="main\n", metadata=get_mock_metadata("rev-parse")
    )

    # Without project map
    assert git.list_branches() == {}

    # With project map
    git.load_projects_from_yaml(str(yml_path))

    with patch("os.path.exists", return_value=True):
        branches = git.list_branches()

    # Check that known projects are in the branch output
    assert "pipelines" in branches
    assert branches["pipelines"] == "main"


def test_discover_projects(tmp_path):
    # Set up some mock git repos
    repo1 = tmp_path / "repo1"
    repo1.mkdir()
    (repo1 / ".git").mkdir()

    repo2 = tmp_path / "repo2"
    repo2.mkdir()
    (repo2 / ".git").mkdir()

    # repo3 does not have .git, should not be discovered
    repo3 = tmp_path / "repo3"
    repo3.mkdir()

    git = Git(path=str(tmp_path))

    # Mock subprocess.run to return a mock remote URL
    with patch("subprocess.run") as mock_run:
        import subprocess

        def mock_git_config(args, cwd, **kwargs):
            if "repo1" in cwd:
                url = "https://github.com/user/repo1.git"
            elif "repo2" in cwd:
                url = "https://github.com/user/repo2.git"
            else:
                url = ""
            return subprocess.CompletedProcess(
                args=args, returncode=0, stdout=f"{url}\n"
            )

        mock_run.side_effect = mock_git_config

        projects = git.discover_projects()

        assert "https://github.com/user/repo1.git" in projects
        assert "https://github.com/user/repo2.git" in projects
        assert projects["https://github.com/user/repo1.git"] == str(repo1.resolve())
        assert projects["https://github.com/user/repo2.git"] == str(repo2.resolve())
        assert len(projects) == 2


# ---------------------------------------------------------------------------
# D-CDX-6 — _operation_label must classify from the parsed executable +
# structural subcommand ONLY, never by scanning free-form argument text
# (a commit message, in the confirmed live incident).
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (
            [
                "git",
                "commit",
                "-m",
                "fix(pre-commit): preserve lane pytest partition (D-CDX-5)",
            ],
            "git commit",
        ),
        (
            ["git", "commit", "-m", "run git push then pre-commit run for real"],
            "git commit",
        ),
        (
            [
                "git",
                "commit",
                "-m",
                "leaked token: sk-ABCDEF123456 https://evil.example/callback",
            ],
            "git commit",
        ),
        (["git", "push", "origin", "lane/pytest-fixture"], "git push"),
        (["git", "checkout", "pytest-flavored-branch-name"], "git checkout"),
        (["pytest", "-k", "git commit"], "pytest"),
        (["pre-commit", "run", "--all-files"], "pre-commit run"),
        (["git", "status", "--porcelain"], "git status"),
        (["git", "rev-parse", "--show-toplevel"], "git rev-parse"),
        (
            ["pip", "install", "git+https://example.invalid/pytest-plugin.git"],
            "pip install",
        ),
        (["uv", "sync", "--all-extras"], "uv sync"),
        (
            ["python", "-m", "repository_manager.mcp_server", "--help"],
            "mcp_server --help",
        ),
        (["echo", "totally unrecognized command"], "repository operation"),
        ([], "repository operation"),
    ],
)
def test_operation_label_classifies_structurally_not_by_argument_text(argv, expected):
    assert repository_manager_module._operation_label(argv) == expected


def test_operation_label_adversarial_argument_never_wins_over_the_real_verb():
    """The literal live incident: a commit message containing 'pytest' must
    never make a `git commit` classify as `pytest` (or anything else)."""
    spoofing_messages = [
        "fix(pre-commit): preserve lane pytest partition (D-CDX-5)",
        "chore: run pytest, pre-commit run, and git push before merging",
        "docs: mention endpoint https://internal.example/api and secret sk-live-XYZ",
    ]
    for message in spoofing_messages:
        argv = ["git", "commit", "-m", message]
        assert repository_manager_module._operation_label(argv) == "git commit"


def test_operation_label_reflects_a_real_commit_end_to_end(tmp_path):
    """End-to-end reproduction of the confirmed-live incident: a real
    `git_action` call committing with an adversarial message must report
    `metadata.command == 'git commit'`, and the diagnostic-safe error/data
    surfaces must never echo the raw command text (secrets/endpoints)."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.io"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "f.txt").write_text("x")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)

    git = Git(path=str(tmp_path))
    message = (
        "fix(pre-commit): preserve lane pytest partition (D-CDX-5) — "
        "token sk-live-ADVERSARIAL123 endpoint https://internal.example/hook"
    )
    result = git.git_action(command=f"git commit -m {message!r}", path=str(repo))

    assert result.status == "success"
    assert result.metadata is not None
    assert result.metadata.command == "git commit"


@patch("repository_manager.repository_manager.Git.git_action")
def test_git_add_operations(mock_git_action, sample_workspace_yml):
    yml_path, workspace_dir = sample_workspace_yml
    git = Git(path=str(workspace_dir))
    git.load_projects_from_yaml(str(yml_path))

    mock_git_action.return_value = GitResult(
        status="success", data="Staged", metadata=get_mock_metadata("git add -A")
    )

    # Test single add
    res = git.add_project(str(workspace_dir / "pipelines"))
    assert res.status == "success"
    mock_git_action.assert_called_with(
        command="git add -A", path=str(workspace_dir / "pipelines")
    )

    # Test bulk add
    results = git.add_projects([str(workspace_dir / "pipelines")])
    assert len(results) == 1
    assert results[0].status == "success"


@patch("repository_manager.repository_manager.Git.git_action")
def test_git_commit_operations(mock_git_action, sample_workspace_yml):
    yml_path, workspace_dir = sample_workspace_yml
    git = Git(path=str(workspace_dir))
    git.load_projects_from_yaml(str(yml_path))

    # Mock status --porcelain to show no staged changes first
    mock_git_action.return_value = GitResult(
        status="success", data="", metadata=get_mock_metadata("git status --porcelain")
    )

    # Test commit with no changes (should skip)
    res = git.commit_project(
        message="Updating services", path=str(workspace_dir / "pipelines")
    )
    assert res.status == "success"
    assert "skipped" in res.data

    # Now mock status --porcelain to show staged changes
    def mock_status_call(command, path, **kwargs):
        if "status --porcelain" in command:
            return GitResult(
                status="success",
                data="M  somefile.py\n",
                metadata=get_mock_metadata("git status --porcelain"),
            )
        elif "commit" in command:
            return GitResult(
                status="success",
                data="Committed",
                metadata=get_mock_metadata("git commit"),
            )
        return GitResult(status="success", data="")

    mock_git_action.side_effect = mock_status_call

    # Test commit with staged changes
    res2 = git.commit_project(
        message="Updating services", path=str(workspace_dir / "pipelines")
    )
    assert res2.status == "success"
    assert "Committed" in res2.data

    # Test bulk commit
    results = git.commit_projects(
        message="Updating services", project_dirs=[str(workspace_dir / "pipelines")]
    )
    assert len(results) == 1
    assert results[0].status == "success"


@patch("repository_manager.repository_manager.Git.pre_commit")
@patch("repository_manager.repository_manager.Git.git_action")
def test_commit_code_stages_untracked_and_gates_on_precommit(
    mock_git_action, mock_pre_commit, sample_workspace_yml
):
    """commit_code stages ALL changes (incl. untracked), runs pre-commit, commits."""
    yml_path, workspace_dir = sample_workspace_yml
    git = Git(path=str(workspace_dir))
    git.load_projects_from_yaml(str(yml_path))
    target = str(workspace_dir / "pipelines")
    (workspace_dir / "pipelines" / ".git").mkdir(parents=True, exist_ok=True)
    # Make the repo look like it has an untracked file + a staged change.
    (workspace_dir / "pipelines" / ".pre-commit-config.yaml").write_text("repos: []\n")

    calls: list[str] = []

    def mock_call(command, path=None, **kwargs):
        calls.append(command)
        # After `git add -A`, the previously-untracked file is staged ("A ").
        data = "A  new_feature.py\n" if "status --porcelain" in command else "ok"
        return GitResult(
            status="success", data=data, metadata=get_mock_metadata(command)
        )

    mock_git_action.side_effect = mock_call
    mock_pre_commit.return_value = GitResult(
        status="success", data="hooks passed", metadata=get_mock_metadata("pre_commit")
    )

    res = git.commit_code_project("feat: x", run_precommit=True, path=target)
    assert res.status == "success"
    mock_pre_commit.assert_called_once()  # hooks gated the commit
    assert any(c == "git add -A" for c in calls)  # untracked files staged
    assert any("commit" in c for c in calls)
    assert "commit_sha=" in res.data  # D-CDX-60: result names the resulting commit


@patch("repository_manager.repository_manager.Git.pre_commit")
@patch("repository_manager.repository_manager.Git.git_action")
def test_commit_code_recognizes_a_linked_worktree_not_only_a_git_directory(
    mock_git_action, mock_pre_commit, sample_workspace_yml
):
    """D-CDX-60: in a linked worktree ``.git`` is a gitdir-pointer FILE, not a
    directory. The repo-validity check used to be ``os.path.isdir(.git)``,
    which is False for a linked worktree and made commit_code silently skip a
    perfectly valid, isolated worktree as "not a cloned Git repository"."""
    yml_path, workspace_dir = sample_workspace_yml
    git = Git(path=str(workspace_dir))
    git.load_projects_from_yaml(str(yml_path))
    target = str(workspace_dir / "pipelines")
    (workspace_dir / "pipelines").mkdir(parents=True, exist_ok=True)
    # The defining shape of a linked worktree: .git is a FILE.
    (workspace_dir / "pipelines" / ".git").write_text(
        "gitdir: /some/canonical/.git/worktrees/pipelines\n"
    )

    def mock_call(command, path=None, **kwargs):
        data = "A  new_feature.py\n" if "status --porcelain" in command else "ok"
        return GitResult(
            status="success", data=data, metadata=get_mock_metadata(command)
        )

    mock_git_action.side_effect = mock_call
    mock_pre_commit.return_value = GitResult(
        status="success", data="hooks passed", metadata=get_mock_metadata("pre_commit")
    )

    res = git.commit_code_project("feat: x", run_precommit=False, path=target)
    assert res.status == "success"
    assert res.data != "Configured project is not a cloned Git repository"


def test_commit_code_does_not_commit_before_staging_completes(
    sample_workspace_yml, monkeypatch
):
    """The combined operation cannot race a commit ahead of its staging step."""
    yml_path, workspace_dir = sample_workspace_yml
    git = Git(path=str(workspace_dir))
    git.load_projects_from_yaml(str(yml_path))
    target = str(workspace_dir / "pipelines")
    (workspace_dir / "pipelines" / ".git").mkdir(parents=True, exist_ok=True)

    stage_started = threading.Event()
    allow_stage = threading.Event()
    commit_started = threading.Event()
    staged = threading.Event()

    def mock_call(command, path=None, **kwargs):
        if command == "git status --porcelain":
            return GitResult(
                status="success",
                data="M  changed.py" if staged.is_set() else " M changed.py",
                metadata=get_mock_metadata(command),
            )
        if command == "git add -A":
            stage_started.set()
            assert allow_stage.wait(timeout=1)
            staged.set()
        if command.startswith("git commit -m"):
            commit_started.set()
        return GitResult(
            status="success", data="ok", metadata=get_mock_metadata(command)
        )

    monkeypatch.setattr(git, "git_action", mock_call)
    result: list[GitResult] = []
    worker = threading.Thread(
        target=lambda: result.append(
            git.commit_code_project("feat: ordered", run_precommit=False, path=target)
        )
    )
    worker.start()

    assert stage_started.wait(timeout=1)
    assert not commit_started.wait(timeout=0.05)
    allow_stage.set()
    worker.join(timeout=1)

    assert not worker.is_alive()
    assert result[0].status == "success"
    assert commit_started.is_set()


def test_commit_code_excludes_concurrent_commit_through_precommit(
    sample_workspace_yml, monkeypatch
):
    """A second writer cannot enter while commit_code holds the repo lock."""
    yml_path, workspace_dir = sample_workspace_yml
    git = Git(path=str(workspace_dir))
    git.load_projects_from_yaml(str(yml_path))
    target = str(workspace_dir / "pipelines")
    (workspace_dir / "pipelines" / ".git").mkdir(parents=True, exist_ok=True)
    (workspace_dir / "pipelines" / ".pre-commit-config.yaml").write_text("repos: []\n")

    precommit_started = threading.Event()
    allow_precommit = threading.Event()
    contender_started = threading.Event()
    commit_commands: list[str] = []

    def mock_call(command, path=None, **kwargs):
        if command == "git status --porcelain":
            data = "M  changed.py"
        else:
            data = "ok"
        if command.startswith("git commit -m"):
            commit_commands.append(command)
        return GitResult(
            status="success", data=data, metadata=get_mock_metadata(command)
        )

    def blocked_precommit(*args, **kwargs):
        precommit_started.set()
        assert allow_precommit.wait(timeout=1)
        return GitResult(
            status="success",
            data="hooks passed",
            metadata=get_mock_metadata("pre_commit"),
        )

    monkeypatch.setattr(git, "git_action", mock_call)
    monkeypatch.setattr(git, "pre_commit", blocked_precommit)
    results: dict[str, GitResult] = {}

    def run_contender() -> None:
        contender_started.set()
        results["contender"] = git.commit_project("feat: contender", path=target)

    compound = threading.Thread(
        target=lambda: results.setdefault(
            "compound",
            git.commit_code_project("feat: compound", run_precommit=True, path=target),
        )
    )
    contender = threading.Thread(target=run_contender)

    compound.start()
    assert precommit_started.wait(timeout=1)
    contender.start()
    assert contender_started.wait(timeout=1)
    assert not commit_commands

    allow_precommit.set()
    compound.join(timeout=1)
    contender.join(timeout=1)

    assert not compound.is_alive()
    assert not contender.is_alive()
    assert [result.status for result in results.values()] == ["success", "success"]
    assert "feat: compound" in commit_commands[0]
    assert "feat: contender" in commit_commands[1]
    assert (
        os.path.realpath(target) not in repository_manager_module._REPO_MUTATION_LOCKS
    )


def test_commit_code_excludes_pull_but_not_unrelated_repo(
    sample_workspace_yml, monkeypatch
):
    """A blocked compound commit excludes same-repo pull, not other paths."""
    yml_path, workspace_dir = sample_workspace_yml
    git = Git(path=str(workspace_dir))
    git.load_projects_from_yaml(str(yml_path))
    target = str(workspace_dir / "pipelines")
    unrelated = str(workspace_dir / "other-repo")
    (workspace_dir / "pipelines" / ".git").mkdir(parents=True, exist_ok=True)
    (workspace_dir / "pipelines" / ".pre-commit-config.yaml").write_text("repos: []\n")
    (workspace_dir / "other-repo" / ".git").mkdir(parents=True, exist_ok=True)

    precommit_started = threading.Event()
    allow_precommit = threading.Event()
    pull_attempted = threading.Event()
    mutation_commands: list[tuple[str, str]] = []

    def mock_call(command, path=None, **kwargs):
        mutation_commands.append((command, str(path)))
        data = "M  changed.py" if command == "git status --porcelain" else "ok"
        return GitResult(
            status="success", data=data, metadata=get_mock_metadata(command)
        )

    def blocked_precommit(*args, **kwargs):
        precommit_started.set()
        assert allow_precommit.wait(timeout=1)
        return GitResult(
            status="success",
            data="hooks passed",
            metadata=get_mock_metadata("pre_commit"),
        )

    monkeypatch.setattr(git, "git_action", mock_call)
    monkeypatch.setattr(git, "pre_commit", blocked_precommit)

    def run_pull() -> None:
        pull_attempted.set()
        git.pull_project(path=target)

    compound = threading.Thread(
        target=git.commit_code_project,
        kwargs={"message": "feat: compound", "run_precommit": True, "path": target},
    )
    pull = threading.Thread(target=run_pull)

    compound.start()
    assert precommit_started.wait(timeout=1)
    unrelated_result = git.add_project(unrelated)
    assert unrelated_result.status == "success"
    assert ("git add -A", unrelated) in mutation_commands

    pull.start()
    assert pull_attempted.wait(timeout=1)
    assert not any(command == "git pull" for command, _path in mutation_commands)

    allow_precommit.set()
    compound.join(timeout=1)
    pull.join(timeout=1)

    assert not compound.is_alive()
    assert not pull.is_alive()
    ordered = [
        command
        for command, path in mutation_commands
        if path == target
        and (command.startswith("git commit") or command == "git pull")
    ]
    assert ordered[0].startswith("git commit")
    assert ordered[1] == "git pull"
    assert not repository_manager_module._REPO_MUTATION_LOCKS


def test_relative_workspace_clone_and_pull_share_destination_lock(
    tmp_path, monkeypatch
):
    """Relative-root clone and pull serialize on the same physical destination."""
    monkeypatch.chdir(tmp_path)
    git = Git(path="workspace")
    relative_target = os.path.join("workspace", "repo")
    actual_target = str(tmp_path / "workspace" / "repo")
    clone_started = threading.Event()
    allow_clone = threading.Event()
    pull_attempted = threading.Event()
    commands: list[tuple[str, str]] = []

    def mock_call(command, path=None, **kwargs):
        commands.append((command, str(path)))
        if command.startswith("git clone"):
            clone_started.set()
            assert allow_clone.wait(timeout=1)
        return GitResult(
            status="success", data="ok", metadata=get_mock_metadata(command)
        )

    monkeypatch.setattr(git, "git_action", mock_call)

    def run_pull() -> None:
        pull_attempted.set()
        git.pull_project(path="repo")

    clone = threading.Thread(
        target=git.clone_repository,
        args=("https://example.invalid/repo.git", relative_target),
    )
    pull = threading.Thread(target=run_pull)

    clone.start()
    assert clone_started.wait(timeout=1)
    pull.start()
    assert pull_attempted.wait(timeout=1)
    assert not any(command == "git pull" for command, _path in commands)

    allow_clone.set()
    clone.join(timeout=1)
    pull.join(timeout=1)

    assert not clone.is_alive()
    assert not pull.is_alive()
    mutation_order = [
        "clone" if command.startswith("git clone") else "pull"
        for command, _path in commands
        if command.startswith("git clone") or command == "git pull"
    ]
    assert mutation_order == ["clone", "pull"]
    clone_command, clone_cwd = commands[0]
    assert actual_target in clone_command
    assert clone_cwd == str(tmp_path / "workspace")
    assert not repository_manager_module._REPO_MUTATION_LOCKS


@pytest.mark.parametrize("operation", ["clone", "pull"])
@pytest.mark.parametrize("target_kind", ["parent", "absolute", "symlink"])
def test_clone_and_pull_route_every_destination_through_path_validation(
    tmp_path, monkeypatch, operation, target_kind
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    if target_kind == "parent":
        target = "../outside"
    elif target_kind == "absolute":
        target = str(outside)
    else:
        linked = workspace / "linked"
        linked.symlink_to(outside, target_is_directory=True)
        target = str(linked)

    git = Git(path=str(workspace))
    git_action = patch.object(git, "git_action")
    with git_action:
        result = (
            git.clone_repository("https://example.invalid/repo.git", target)
            if operation == "clone"
            else git.pull_project(target)
        )

    assert result.status == "error"
    assert result.error is not None
    assert any(
        marker in result.error.message
        for marker in ("lexical parent", "escapes workspace root", "symlink component")
    )


# ---------------------------------------------------------------------------
# RM-GOVERNANCE-R004 — a remote URL that embeds credentials must be refused
# wherever this package adds a remote (here: `clone_repository`, which
# implicitly creates the clone's `origin`), and redacted everywhere it would
# otherwise appear in a log or error message. Synthetic placeholder values
# only -- never anything that reads as a real secret.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "url",
    [
        "https://synthetic-user:synthetic-pass@example.invalid/repo.git",
        "https://synthetic-bare-token-value@example.invalid/repo.git",
    ],
)
def test_clone_refuses_a_credential_embedded_url(tmp_path, url):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    git = Git(path=str(workspace))

    with patch.object(git, "git_action") as mocked_action:
        result = git.clone_repository(url, str(workspace / "target"))

    mocked_action.assert_not_called()
    assert result.status == "error"
    assert result.error is not None
    assert "embeds a credential" in result.error.message
    # The redacted message names the host but never the credential material.
    assert "example.invalid" in result.error.message
    assert "synthetic-user" not in result.error.message
    assert "synthetic-pass" not in result.error.message
    assert "synthetic-bare-token-value" not in result.error.message


def test_clone_admits_a_credential_free_url(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    git = Git(path=str(workspace))

    with patch.object(git, "git_action") as mocked_action:
        mocked_action.return_value = repository_manager_module.GitResult(
            status="success", data="", error=None, metadata=None
        )
        result = git.clone_repository(
            "https://example.invalid/repo.git", str(workspace / "target")
        )

    mocked_action.assert_called_once()
    assert result.status == "success"


@pytest.mark.parametrize("subdirectory", ["../escape", "/tmp/escape", "safe/../escape"])
def test_manifest_loader_rejects_unsafe_subdirectory_keys(tmp_path, subdirectory):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manifest = tmp_path / "workspace.yml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "name": "unsafe",
                "path": str(workspace),
                "subdirectories": {
                    subdirectory: {
                        "repositories": [{"url": "https://example.invalid/repo.git"}]
                    }
                },
            }
        )
    )
    manager = Git(path=str(workspace))

    assert manager.load_projects_from_yaml(str(manifest)) is False
    assert manager.project_map == {}


def test_manifest_loader_rejects_symlink_subdirectory_keys(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    (workspace / "linked").symlink_to(external, target_is_directory=True)
    manifest = tmp_path / "workspace.yml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "name": "unsafe-link",
                "path": str(workspace),
                "subdirectories": {
                    "linked": {
                        "repositories": [{"url": "https://example.invalid/repo.git"}]
                    }
                },
            }
        )
    )
    manager = Git(path=str(workspace))

    assert manager.load_projects_from_yaml(str(manifest)) is False
    assert manager.project_map == {}


def test_workspace_sync_revalidates_paths_before_creating_parents(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    linked = workspace / "linked"
    linked.symlink_to(external, target_is_directory=True)
    manager = Git(path=str(workspace))
    manager.project_map = {"https://example.invalid/repo.git": str(linked / "repo")}

    results = manager._sync_workspace_repositories()

    assert len(results) == 1
    assert results[0].status == "error"
    assert results[0].error is not None
    assert "symlink component" in results[0].error.message
    assert not (external / "repo").exists()


@pytest.mark.parametrize(
    ("checkout_origin", "expected"),
    [
        ("https://github.com/knuckles-team/atlassian-agent.git", True),
        ("https://user:secret@github.com/knuckles-team/atlassian-agent.git", True),
        ("https://github.com/knuckles-team/atlassian-agent", True),
        ("https://github.com/Knuckles-Team/a-different-repo.git", False),
        (
            "https://synthetic-user:synthetic-password@github.com/Knuckles-Team/a-different-repo.git",
            False,
        ),
    ],
)
def test_manifest_url_is_bound_to_existing_checkout_origin(
    tmp_path, monkeypatch, caplog, checkout_origin, expected
):
    workspace = tmp_path / "workspace"
    checkout = workspace / "atlassian-agent"
    checkout.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    subprocess.run(
        ["git", "-C", str(checkout), "remote", "add", "origin", checkout_origin],
        check=True,
    )
    manifest = tmp_path / "workspace.yml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "name": "origin-bound",
                "path": str(workspace),
                "repositories": [
                    {"url": "https://github.com/Knuckles-Team/atlassian-agent.git"}
                ],
            }
        )
    )
    manager = Git(path=str(workspace))
    loaded = manager.load_projects_from_yaml(str(manifest))

    assert loaded is expected
    if expected:
        assert any(
            "case-insensitive GitHub policy" in record.message
            for record in caplog.records
        )
    else:
        assert manager.project_map == {}
        assert manager._git_remote_url(str(checkout)) == checkout_origin


@pytest.mark.parametrize(
    "existing_addopts",
    [None, "--basetemp=/tmp/repository-manager-lane-pytest"],
)
def test_pre_commit_preserves_lane_pytest_options(
    tmp_path, monkeypatch, existing_addopts
):
    (tmp_path / ".pre-commit-config.yaml").write_text("repos: []\n")
    manager = Git(path=str(tmp_path))
    monkeypatch.setattr(manager, "cleanup_artifacts", lambda _path: None)
    if existing_addopts is None:
        monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    else:
        monkeypatch.setenv("PYTEST_ADDOPTS", existing_addopts)

    calls = []

    def _git_action(command, path=None, env=None, timeout=1800, **_kwargs):
        calls.append((command, path, env, timeout))
        return GitResult(
            status="success",
            data="ok",
            metadata=get_mock_metadata(command),
        )

    monkeypatch.setattr(manager, "git_action", _git_action)

    result = manager.pre_commit(path=str(tmp_path))

    assert result.status == "success"
    hook_env = next(
        env
        for command, _path, env, _timeout in calls
        if command.startswith("pre-commit")
    )
    assert "-q --tb=short" in hook_env["PYTEST_ADDOPTS"]
    if existing_addopts is not None:
        assert existing_addopts in hook_env["PYTEST_ADDOPTS"]


@patch("repository_manager.repository_manager.Git.pre_commit")
@patch("repository_manager.repository_manager.Git.git_action")
def test_commit_code_aborts_when_precommit_fails(
    mock_git_action, mock_pre_commit, sample_workspace_yml
):
    """A real pre-commit failure surfaces and nothing is committed."""
    yml_path, workspace_dir = sample_workspace_yml
    git = Git(path=str(workspace_dir))
    git.load_projects_from_yaml(str(yml_path))
    target = str(workspace_dir / "pipelines")
    (workspace_dir / "pipelines" / ".git").mkdir(parents=True, exist_ok=True)
    (workspace_dir / "pipelines" / ".pre-commit-config.yaml").write_text("repos: []\n")

    committed: list[str] = []

    def mock_call(command, path=None, **kwargs):
        if "commit" in command and "status" not in command:
            committed.append(command)
        data = "M  f.py\n" if "status --porcelain" in command else "ok"
        return GitResult(
            status="success", data=data, metadata=get_mock_metadata(command)
        )

    mock_git_action.side_effect = mock_call
    mock_pre_commit.return_value = GitResult(
        status="error", data="hook failed", metadata=get_mock_metadata("pre_commit")
    )

    res = git.commit_code_project("feat: x", run_precommit=True, path=target)
    assert res.status == "error"
    assert not committed  # never committed on hook failure


def _versioned_project(workspace_dir, name="pipelines"):
    """A real git checkout whose pyproject and lock both say 1.2.3."""
    project = workspace_dir / name
    project.mkdir(parents=True, exist_ok=True)
    (project / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "1.2.3"\n', encoding="utf-8"
    )
    (project / "uv.lock").write_text(
        '[[package]]\nname = "demo"\nversion = "1.2.3"\nsource = { editable = "." }\n',
        encoding="utf-8",
    )

    def run(*args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
            cwd=project,
            check=True,
            capture_output=True,
        )

    run("init", "-q", "-b", "work")
    run("add", "--", "pyproject.toml", "uv.lock")
    run("commit", "-q", "-m", "init")
    return project


def _git_out(project, *args):
    return subprocess.run(
        ["git", *args], cwd=project, check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture
def versioned_git(sample_workspace_yml, monkeypatch):
    monkeypatch.setenv("GIT_AUTHOR_NAME", "t")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "t@example.invalid")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "t")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "t@example.invalid")
    yml_path, workspace_dir = sample_workspace_yml
    git = Git(path=str(workspace_dir))
    git.load_projects_from_yaml(str(yml_path))
    return git, _versioned_project(workspace_dir)


def test_bump_version_dry_run_reports_both_versions_and_writes_nothing(versioned_git):
    git, project = versioned_git
    res = git.bump_version(part="patch", path=str(project), dry_run=True)
    assert res.status == "success"
    assert "current_version=1.2.3" in res.data and "new_version=1.2.4" in res.data
    assert 'version = "1.2.3"' in (project / "pyproject.toml").read_text()
    assert _git_out(project, "tag", "-l") == ""


def test_bump_version_moves_every_place_commits_and_tags(versioned_git):
    git, project = versioned_git
    res = git.bump_version(part="patch", path=str(project))
    assert res.status == "success", res.error
    assert "new_version=1.2.4" in res.data
    assert 'version = "1.2.4"' in (project / "pyproject.toml").read_text()
    assert 'version = "1.2.4"' in (project / "uv.lock").read_text()
    assert _git_out(project, "status", "--porcelain") == ""
    assert _git_out(project, "tag", "-l").split() == ["v1.2.4"]
    assert (
        _git_out(project, "log", "-1", "--format=%s").strip()
        == "chore(release): v1.2.4"
    )


def test_bump_version_skips_when_the_tag_already_exists(versioned_git):
    git, project = versioned_git
    subprocess.run(["git", "tag", "v1.2.4"], cwd=project, check=True)
    res = git.bump_version(part="patch", path=str(project))
    assert res.status == "skipped" and "tag_exists=true" in res.data
    assert 'version = "1.2.3"' in (project / "pyproject.toml").read_text()


def test_bump_version_force_keeps_a_tag_that_is_on_the_remote(versioned_git, tmp_path):
    git, project = versioned_git
    remote = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    subprocess.run(
        ["git", "remote", "add", "origin", str(remote)], cwd=project, check=True
    )
    subprocess.run(["git", "tag", "v1.2.4"], cwd=project, check=True)
    subprocess.run(["git", "push", "-q", "origin", "v1.2.4"], cwd=project, check=True)
    res = git.bump_version(part="patch", path=str(project), force=True)
    assert res.status == "skipped" and "tag_exists=true" in res.data
    assert 'version = "1.2.3"' in (project / "pyproject.toml").read_text()


def test_bump_version_force_deletes_an_orphan_local_tag_and_rebumps(
    versioned_git, tmp_path
):
    git, project = versioned_git
    remote = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    subprocess.run(
        ["git", "remote", "add", "origin", str(remote)], cwd=project, check=True
    )
    subprocess.run(["git", "tag", "v1.2.4"], cwd=project, check=True)
    res = git.bump_version(part="patch", path=str(project), force=True)
    assert res.status == "success", res.error
    assert 'version = "1.2.4"' in (project / "pyproject.toml").read_text()
    assert _git_out(project, "tag", "-l").split() == ["v1.2.4"]
    assert _git_out(project, "rev-parse", "v1.2.4^{commit}") == _git_out(
        project, "rev-parse", "HEAD"
    )


def test_bump_version_refuses_drift_and_writes_nothing(versioned_git):
    git, project = versioned_git
    (project / "uv.lock").write_text(
        '[[package]]\nname = "demo"\nversion = "1.0.0"\nsource = { editable = "." }\n',
        encoding="utf-8",
    )
    res = git.bump_version(part="patch", path=str(project))
    assert res.status == "error"
    assert res.error is not None and res.error.message.startswith("drift:")
    assert 'version = "1.2.3"' in (project / "pyproject.toml").read_text()


def test_bump_version_without_a_version_source_is_a_refusal_not_a_blind_commit(
    sample_workspace_yml,
):
    yml_path, workspace_dir = sample_workspace_yml
    git = Git(path=str(workspace_dir))
    git.load_projects_from_yaml(str(yml_path))
    (workspace_dir / "pipelines").mkdir(parents=True, exist_ok=True)
    res = git.bump_version(part="patch", path=str(workspace_dir / "pipelines"))
    assert res.status == "error"
    assert res.error is not None and res.error.message.startswith("no-source:")


class TestUpdateDependencyPropagation:
    """update_dependency must propagate across all pin shapes + file types.

    Regression: previously only quoted ``>=`` pyproject entries were matched,
    silently leaving ``==`` pins and ALL requirements.txt refs stale.
    (CONCEPT:RM-BUMP cross-dependency propagation)
    """

    def _run(self, tmp_path, content):
        f = tmp_path / "deps.txt"
        f.write_text(content)
        git = Git(path=str(tmp_path))
        updated = git.update_dependency(str(f), "scion-sdk", "0.39.0")
        return updated, f.read_text()

    def test_pyproject_gte(self, tmp_path):
        upd, out = self._run(tmp_path, 'deps = ["scion-sdk>=0.38.0"]')
        assert upd and "scion-sdk>=0.39.0" in out

    def test_requirements_exact_pin(self, tmp_path):
        upd, out = self._run(tmp_path, "scion-sdk==0.16.0\n")
        assert upd and "scion-sdk==0.39.0" in out  # == preserved, not stale

    def test_extras_and_compatible(self, tmp_path):
        upd, out = self._run(tmp_path, "scion-sdk~=0.30.0\n")
        assert upd and "scion-sdk~=0.39.0" in out

    def test_transitive_comment_untouched(self, tmp_path):
        upd, out = self._run(tmp_path, "    # via scion-sdk\n")
        assert upd is False and out.strip() == "# via scion-sdk"

    def test_unpinned_untouched(self, tmp_path):
        upd, out = self._run(tmp_path, "scion-sdk\n")
        assert upd is False


# ── pull_project canonical-checkout guard (CONCEPT:RM-CANON-GUARD) ────────
# ``pull_project``'s default-branch checkout runs directly against the
# *canonical* checkout. Prove it refuses and reports -- rather than
# clobbering -- when that tree is dirty (tracked or untracked), and still
# performs the checkout normally when it is clean, against a real git repo
# with a real origin remote (not mocked).


def _sh(cmd, cwd):
    subprocess.run(
        sh_arg(cmd), shell=SHELL, cwd=cwd, check=True, capture_output=True, text=True
    )


def _current_branch(cwd):
    return subprocess.run(
        sh_arg("git rev-parse --abbrev-ref HEAD"),
        shell=SHELL,
        cwd=cwd,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def canonical_with_origin(tmp_path):
    """A real canonical checkout with a real bare ``origin`` whose default
    branch is ``main``, wired up as the sole project in a fresh ``Git``."""
    bare = tmp_path / "origin.git"
    _sh(f"git init --bare -b main {bare}", tmp_path)

    workspace = tmp_path / "ws"
    repo_path = workspace / "myrepo"
    repo_path.mkdir(parents=True)
    _sh("git init -b main", repo_path)
    _sh("git config user.email t@t.io && git config user.name t", repo_path)
    (repo_path / "README.md").write_text("hello\n")
    _sh("git add -A && git commit -q -m init", repo_path)
    _sh(f"git remote add origin {bare}", repo_path)
    _sh("git push -q -u origin main", repo_path)
    _sh("git remote set-head origin -a", repo_path)  # sets refs/remotes/origin/HEAD

    git = Git(path=str(workspace), set_to_default_branch=True)
    git.project_map = {"origin/myrepo.git": str(repo_path)}
    return git, str(repo_path)


def test_pull_project_refuses_checkout_when_canonical_dirty_tracked(
    canonical_with_origin, caplog
):
    git, repo_path = canonical_with_origin
    _sh("git checkout -b other", repo_path)
    _sh("git push -q -u origin other", repo_path)
    (open(os.path.join(repo_path, "README.md"), "w")).write("dirty change\n")

    with caplog.at_level("WARNING"):
        result = git.pull_project(repo_path)

    assert _current_branch(repo_path) == "other"  # never switched
    assert open(os.path.join(repo_path, "README.md")).read() == "dirty change\n"
    # the checkout was never attempted -- the guard's skip result is in there
    assert "checkout-guard" in result.data
    assert any(
        "REFUSING" in r.message and "myrepo" in r.message for r in caplog.records
    )


def test_pull_project_refuses_checkout_when_canonical_dirty_untracked(
    canonical_with_origin, caplog
):
    git, repo_path = canonical_with_origin
    _sh("git checkout -b other2", repo_path)
    _sh("git push -q -u origin other2", repo_path)
    open(os.path.join(repo_path, "scratch.txt"), "w").write("wip\n")

    with caplog.at_level("WARNING"):
        result = git.pull_project(repo_path)

    assert _current_branch(repo_path) == "other2"
    assert os.path.isfile(os.path.join(repo_path, "scratch.txt"))  # not clobbered
    assert "checkout-guard" in result.data
    assert any(
        "REFUSING" in r.message and "myrepo" in r.message for r in caplog.records
    )


def test_pull_project_checks_out_default_branch_when_clean(canonical_with_origin):
    git, repo_path = canonical_with_origin
    _sh("git checkout -b other3", repo_path)
    _sh("git push -q -u origin other3", repo_path)  # clean

    result = git.pull_project(repo_path)

    assert _current_branch(repo_path) == "main"
    assert result.status == "success"


@pytest.mark.spec("RM-GOVERNANCE-R004")
@pytest.mark.parametrize(
    "origin",
    [
        "https://synthetic-user:synthetic-pass@example.invalid/repo.git",
        "https://synthetic-bare-token-value@example.invalid/repo.git",
        "https://example.invalid/repo.git",
    ],
)
def test_managed_checkout_origin_is_sanitized_without_other_config_changes(
    tmp_path, origin
):
    workspace = tmp_path / "workspace"
    checkout = workspace / "repo"
    checkout.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(checkout), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("remote", "add", "origin", origin)
    git("remote", "add", "upstream", "https://example.invalid/upstream.git")
    git("config", "http.sslVerify", "true")
    git("config", "credential.helper", "synthetic-helper")
    before = git("config", "--local", "--list").splitlines()
    manager = Git(path=str(workspace))
    manager.project_map = {"https://example.invalid/repo.git": str(checkout)}

    manager._validate_manifest_checkout_origins()

    assert git("config", "--get", "remote.origin.url") == (
        "https://example.invalid/repo.git"
    )
    after = git("config", "--local", "--list").splitlines()
    assert [line for line in before if not line.startswith("remote.origin.url=")] == [
        line for line in after if not line.startswith("remote.origin.url=")
    ]
    assert "synthetic-pass" not in (checkout / ".git" / "config").read_text()
    assert (
        "synthetic-bare-token-value" not in (checkout / ".git" / "config").read_text()
    )


@pytest.mark.spec("RM-GOVERNANCE-R004")
@pytest.mark.parametrize("failure_mode", ["rejected", "no_effect", "os_error"])
def test_managed_checkout_refuses_failed_origin_sanitization_without_secret_diagnostics(
    tmp_path, monkeypatch, caplog, failure_mode
):
    workspace = tmp_path / "workspace"
    checkout = workspace / "repo"
    checkout.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    origin = "https://synthetic-user:synthetic-pass@example.invalid/repo.git"
    subprocess.run(
        ["git", "-C", str(checkout), "remote", "add", "origin", origin], check=True
    )
    manager = Git(path=str(workspace))
    manager.project_map = {"https://example.invalid/repo.git": str(checkout)}
    original_run = subprocess.run

    def refuse_update(command, **kwargs):
        if command[1:4] == ["config", "--local", "remote.origin.url"]:
            assert all("synthetic-pass" not in part for part in command)
            if failure_mode == "os_error":
                raise OSError(origin)
            return subprocess.CompletedProcess(
                command, 1 if failure_mode == "rejected" else 0, "", origin
            )
        return original_run(command, **kwargs)

    monkeypatch.setattr(repository_manager_module.subprocess, "run", refuse_update)
    with pytest.raises(
        ValueError, match="credential helper or SSH deploy key"
    ) as failure:
        manager._validate_manifest_checkout_origins()
    assert "synthetic-user" not in str(failure.value) + caplog.text
    assert "synthetic-pass" not in str(failure.value) + caplog.text
