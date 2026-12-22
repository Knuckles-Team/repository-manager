# CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT — Test specification

Governing spec: [spec.md](spec.md).

Proof level: served tests enter through the MCP server built by `create_mcp_server` and a fastmcp `Client`; the engine is a recorded engine or a fixture. No live engine is required for ordinary validation.

## Positive

- `tests/test_default_content_surfaces.py::test_default_content_surfaces`. The listings include the packaged skills, ontology and prompts. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R001)*
- `tests/test_destructive_declaration.py::test_destructive_actions_are_declared_and_take_confirm`. The declared tools carry the destructive hint and a `confirm` argument, no `allow_` argument exists, read tools do not carry the hint, and the audit tool only reads. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R005)*
- `tests/test_ontology_extends_core.py::test_pack_declares_no_core_term`. The packaged Turtle redeclares no core class or property. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R006)*
- `tests/test_tool_effects.py::test_every_served_tool_is_a_read_or_a_confirmed_change`. Every tool of the built server is compared with the reviewed list of reads. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020)*
- `tests/test_tool_effects.py::test_a_confirmed_change_runs`. A confirmed change stages the file. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020)*
- `tests/test_tool_effects.py::test_lane_env_creates_nothing`. The lane environment read leaves the workspace unchanged. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020)*
- `tests/test_tool_effects.py::test_workspace_tools_work_on_the_loaded_manifest`. The project, branch and bulk tools answer for the declared repository. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R021)*
- `tests/test_tool_effects.py::test_gate_configuration_tools_take_workspace_names`. A name and the whole workspace both select the checkout. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R021)*
- `tests/test_tool_effects.py::test_a_worker_registers_with_the_documented_defaults`. Omitted arguments take their defaults. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R021)*
- `tests/test_tool_effects.py::test_a_repeated_index_call_gives_the_same_answer`. The same state gives the same changed files twice. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R002)*
- `tests/test_served_git.py::test_a_working_command_is_admitted`. The everyday commands pass. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R022)*
- `tests/test_served_git.py::test_the_served_tool_runs_a_working_command`. A status and an add run through the served tool. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R022)*

## Failure modes

| Row | Failure | Expected | Test |
|---|---|---|---|
| `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020` | A change is called without confirmation | `APPROVAL_REQUIRED`; refs, tree and workspace unchanged, for every changing tool | `tests/test_tool_effects.py::test_every_change_refuses_without_confirmation` |
| `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020` | An action is not classified | It is served as a change | `tests/test_tool_effects.py::test_an_action_nobody_classified_is_a_change` |
| `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R020` | A tool ignores `dry_run` but offers it | It is not offered | `tests/test_tool_effects.py::test_only_a_tool_that_honours_a_dry_run_offers_one` |
| `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R021` | An operation has no effect beyond its call | It is not served | `tests/test_tool_effects.py::test_operations_without_an_effect_are_not_served` |
| `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R022` | A command would run a program, act elsewhere, skip a hook or force a push | It is refused, shortened forms included | `tests/test_served_git.py::test_a_command_beyond_the_repository_is_refused` |
| `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R022` | A refused command reaches the served tool with confirmation | `COMMAND_REFUSED`; no process starts and the checkout is unchanged | `tests/test_served_git.py::test_the_served_tool_refuses_before_anything_runs` |

## Planned

- `tests/test_index_repository_served.py::test_tool_returns_changed_files_only` (planned). Two edited files of a fixture repository produce a page of those files; refusals `unsupported_language` and `invalid_type_mode` leave no state. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R002)*
- `tests/test_repository_hydrate_served.py::test_hydrate_indexes_a_fixture_repository_through_arbora` (planned). The fixture repository indexes through the arbora MCP path and the manifest reads back; `REPOSITORY_UNKNOWN` and `REF_UNRESOLVED` write nothing. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R003)*
- `tests/test_graph_reads.py::test_tree_and_blame_read_from_the_engine` (planned). A recorded engine answers; a repository absent from the engine falls back to the clone. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R004)*
- `tests/test_tool_effects.py::test_no_served_tool_takes_a_command_line` (planned). *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R023)*
- `tests/test_tool_effects.py::test_every_served_tool_has_its_provider` (planned). *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R024)*
