# RM-WORKSPACE-PROCESSES quickstart

Run the served proof of each rollup from a fresh checkout after `uv sync`. Each command enters through the SDK channel runtime or the connector tools, as Arbora does.

- RM-WORKSPACE-PROCESSES-R001.8: `uv run pytest packages/workspace-host/tests/test_hot_path_terminal.py -q`
- RM-WORKSPACE-PROCESSES-R002.5: `uv run pytest packages/workspace-host/tests/test_hot_path_lsp.py -q`
- RM-WORKSPACE-PROCESSES-R003.4: `uv run pytest packages/workspace-host/tests/test_hot_path_dap.py -q`
- RM-WORKSPACE-PROCESSES-R004.7: `uv run pytest packages/workspace-host/tests/test_hot_path_tasks.py -q`
- RM-WORKSPACE-PROCESSES-R005.4: `uv run pytest packages/workspace-host/tests/test_hot_path_ports.py -q`
- RM-WORKSPACE-PROCESSES-R006.6: `uv run pytest packages/workspace-host/tests/test_hot_path_boundary.py -q`
- RM-WORKSPACE-PROCESSES-R007.4: `uv run pytest packages/workspace-host/tests/perf/test_gate_catches_regression.py -q`

The quality gates run with `uv run pytest packages/workspace-host/tests/perf -q`.
