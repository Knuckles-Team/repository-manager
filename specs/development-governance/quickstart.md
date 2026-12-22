# RM-GOVERNANCE — Quickstart

Run the served proof of the provisioning rows from the repository root once they are built:

```text
uv run pytest tests/test_environment_provision.py -q
```

The tests call `rm_workspace` with the actions `provision` and `deprovision` against temporary repositories. They check the receipt, the refusal for a root outside or overlapping the partition, and the refusal to remove a workspace that is dirty, unpushed, stashed or leased. The rows `RM-GOVERNANCE-R038` and `RM-GOVERNANCE-R039` are proven by them.
Governing plan: [plan.md](plan.md).

The shortest path that shows a workspace checkout working is the end-to-end test of `RM-GOVERNANCE-R040`. It allocates a checkout, stages one hunk, commits through the gate and releases.

```bash
uv run pytest tests/test_workspace_checkout.py::test_checkout_edit_commit_and_release_end_to_end

The version control tests and the manual perf run, which prints the host and its load in the report header and never runs in the fast or pre-push selection:

```bash
uv run pytest tests/test_workspace_vcs.py
uv run pytest -m perf tests/perf/test_workspace_checkout_budget.py
