# RM-GOVERNANCE — Quickstart

Governing plan: [plan.md](plan.md).

The shortest path that shows a workspace checkout working is the end-to-end test of `RM-GOVERNANCE-R040`. It allocates a checkout, stages one hunk, commits through the gate and releases.

```bash
uv run pytest tests/test_workspace_checkout.py::test_checkout_edit_commit_and_release_end_to_end
```

The version control tests and the manual perf run, which prints the host and its load in the report header and never runs in the fast or pre-push selection:

```bash
uv run pytest tests/test_workspace_vcs.py
uv run pytest -m perf tests/perf/test_workspace_checkout_budget.py
```
