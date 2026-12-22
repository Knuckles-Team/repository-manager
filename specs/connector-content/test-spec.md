# CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT — Test specification

Governing spec: [spec.md](spec.md).

Proof level: served tests enter through the MCP server built by `create_mcp_server` and a fastmcp `Client`; the engine is a recorded engine or a fixture. No live engine is required for ordinary validation.

## Positive

- `tests/test_default_content_surfaces.py::test_default_content_surfaces`. The listings include the packaged skills, ontology and prompts. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R001)*
- `tests/test_destructive_declaration.py::test_destructive_actions_are_declared_and_take_confirm`. The four destructive tools carry the destructive hint and a `confirm` argument, no `allow_` argument exists, read tools do not carry the hint, and the audit tool, which can prune, is not served as read-only. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R005)*
- `tests/test_ontology_extends_core.py::test_pack_declares_no_core_term`. The packaged Turtle redeclares no core class or property. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R006)*

## Planned

- `tests/test_index_repository_served.py::test_tool_returns_changed_files_only` (planned). Two edited files of a fixture repository produce a page of those files; refusals `unsupported_language` and `invalid_type_mode` leave no state. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R002)*
- `tests/test_repository_hydrate_served.py::test_hydrate_indexes_a_fixture_repository_through_arbora` (planned). The fixture repository indexes through the arbora MCP path and the manifest reads back; `REPOSITORY_UNKNOWN` and `REF_UNRESOLVED` write nothing. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R003)*
- `tests/test_graph_reads.py::test_tree_and_blame_read_from_the_engine` (planned). A recorded engine answers; a repository absent from the engine falls back to the clone. *(CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R004)*

## Failure modes

| Row | Invalid input | Missing dependency | Concurrency or race | Partial failure | Retry and idempotency | Timeout or limit | Authz boundary | Upgrade, migration, rollback |
|---|---|---|---|---|---|---|---|---|
| `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R007` | `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R007` (an empty sentence or a broken palette color refuses, named by the bound test) | n/a: the bound test reads no external service | n/a: one test process reads the files | n/a: validation refuses before any upload | n/a: the suite reruns identically | n/a: the suite bounds the run | n/a: the test reads the checkout only | n/a: no state persists between releases |
| `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R008` | `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R008` (a stale digest refuses before any upload) | n/a: the README holds a plain release URL | n/a: one release cuts per version | n/a: a missing asset fails the release procedure | n/a: cutting the release is idempotent | n/a: the release procedure bounds the run | n/a: only the owner cuts a release | n/a: a removed release fails the embed check |

## Row test entries

- `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R007`: `tests/test_repo_video_source.py::test_the_video_source_shape_is_valid` (with the ceiling, grounding and privacy tests beside it): the committed source validates against its shape, stays inside the sentence ceiling, names the document each sentence echoes, and holds no private content.
- `CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R008`: `tests/test_repo_video_source.py::test_the_scene_content_digest_matches_the_sources` (with the release-asset embed test beside it): the recorded scene content digest matches the committed scene sources, and the README links the video by release asset URL.
