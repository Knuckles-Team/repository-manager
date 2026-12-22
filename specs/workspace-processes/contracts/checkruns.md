# Contract — the check run record of task and test runs

Seam between the workspace host and its readers. The connector records one `CheckRun` for each finished task. The editor shows them as problems and test results, and Arbora returns them for the run of affected checks.

Provider: repository-manager RM-WORKSPACE-PROCESSES-R004.3
Consumer: arbora-ide IDE-EDITOR-R002.2
Consumer: arbora ARBORA-OPS-R946.8

## Wire shape

The record is the closed `CheckRun` of `data-model.md`, with `schema_version` 1. Fields are `check_id`, `workspace_id`, `kind` (`task` or `test`), `task_id`, `name`, `state`, `started_at`, `ended_at`, `exit_status`, `signal`, `counts`, `cases`, `findings`, `truncated`, `ingest` and `results_digest`. The connector builds it from the JUnit XML file and the static analysis interchange file (version 2.1.0) in the run's results directory. A list holds at most 1000 cases and 5000 findings and sets `truncated` when it cuts. `workspace.checks.list` returns pages of 100, newest first, with filters on `kind`, `state` and `task_id`. The `message` fields are secret-bearing (`x-secret-bearing`) and the SDK redaction applies by default. A path outside the workspace root is dropped.

## Refusal codes

- `FILE_TOO_LARGE`: a result file is larger than 33554432 bytes. The record is stored with `ingest.status` `failed` and this code.
- `CHECK_RESULT_INVALID`: a result file is malformed, holds a DTD or entities, or is not version 2.1.0. The record is stored with `ingest.status` `failed` and this code.
- `WORKSPACE_NOT_FOUND`: the list names a workspace of another tenant or an absent one.

## Authoritative types

The `CheckRun` model of the connector (planned in `packages/workspace-host/glebe_connector/processes/checks.py`) and the closed record `CheckRun` of `ARBORA-OPS-R946.1`.

## Test vectors

`packages/workspace-host/tests/test_results_ingest.py::test_junit_and_sarif_become_one_check_run` and `packages/workspace-host/tests/test_check_store.py::test_list_pages_filters_retention_and_tenant_scope` in this repository, with recorded sample result files under `tests/fixtures/results` (planned).
