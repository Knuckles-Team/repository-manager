# CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT — Test specification

Governing spec: [spec.md](spec.md).

Proof level: served tests enter through the MCP server built by `create_mcp_server` and a fastmcp `Client`; the engine is a recorded engine or a fixture. No live engine is required for ordinary validation.

## Positive

- `tests/test_default_content_surfaces.py::test_default_content_surfaces`. The listings include the packaged skills, ontology and prompts. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R001)*
- `tests/test_destructive_declaration.py::test_destructive_actions_are_declared_and_take_confirm`. The four destructive tools carry the destructive hint and a `confirm` argument, no `allow_` argument exists, read tools do not carry the hint, and the audit tool, which can prune, is not served as read-only. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R005)*
- `tests/test_ontology_extends_core.py::test_pack_declares_no_core_term`. The packaged Turtle redeclares no core class or property. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R006)*
- `tests/test_connector_declaration.py::test_the_declaration_names_only_what_the_connector_serves`. Every tool and parameter the declaration names is served. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R007)*
- `tests/test_tool_naming_scheme.py::test_every_served_tool_is_in_the_rm_scheme`. Every served tool starts with `rm_`, no `repository_manager_*` tool is served and the survivors are. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R011)*
- `tests/test_tool_naming_scheme.py::test_no_prompt_or_contract_names_a_first_generation_tool`. No prompt or contract names a removed tool. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R011)*

## Planned

- `tests/test_index_repository_served.py::test_tool_returns_changed_files_only` (planned). Two edited files of a fixture repository produce a page of those files; refusals `unsupported_language` and `invalid_type_mode` leave no state. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R002)*
- `tests/test_repository_hydrate_served.py::test_hydrate_indexes_a_fixture_repository_through_arbora` (planned). The fixture repository indexes through the arbora MCP path and the manifest reads back; `REPOSITORY_UNKNOWN` and `REF_UNRESOLVED` write nothing. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R003)*
- `tests/test_graph_reads.py::test_tree_and_blame_read_from_the_engine` (planned). A recorded engine answers; a repository absent from the engine falls back to the clone. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R004)*
