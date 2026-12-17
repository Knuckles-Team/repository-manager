# RM-WORKSPACE-HOST — Quickstart

The shortest path that shows the host working is the served journey. It starts the real SDK server over stdio against a temporary state directory and a recorded checkout port.

```bash
uv run pytest packages/workspace-host/tests/test_served_journey.py -q
```

The journey opens a workspace, lists and writes a file, hits a stale revision, searches, revokes trust, hits the trust refusal, reads the audit events and closes the workspace (`RM-WORKSPACE-HOST-R009.3`).

The limits gate runs separately:

```bash
uv run pytest packages/workspace-host/tests/perf -q
```

It builds its trees at run time, measures each number at the 95th percentile and fails above a limit (`RM-WORKSPACE-HOST-R008.1`).

Run one host by hand with the SDK command `glebe-connector --transport stdio`. Set `WORKSPACE_TENANT`, `WORKSPACE_LOCATION` and `WORKSPACE_STATE_DIR` first. The host stops at start with a named error when a setting is missing.
