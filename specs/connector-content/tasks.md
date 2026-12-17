# CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT — Implementation tasks

Governing spec: [spec.md](spec.md). Design: [plan.md](plan.md). Rows: [requirements.md](requirements.md).

## Tasks

- [x] T001 [US1] CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R001 Declare the fleet identity and serve the packaged content by default
- [ ] T002 [US2] CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R002 Serve the incremental repository index tool
- [ ] T003 [US2] CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R003 Serve repository hydration through the SDK transport
- [ ] T004 [US3] CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R004 Read code from the graph and submit ingest through SourceIngest
- [ ] T005 [US3] CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R005 Destructive actions use the SDK's one declaration and guard
- [ ] T006 [US1] CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R007 Repository manager operator agent.
- [ ] T007 [US1] CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R008 Release engineer agent: validate, build, gate, version and roll out the fleet.
- [ ] T008 [US1] CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R009 Repository maintainer agent.
- [ ] T009 [US1] CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R010 The connector declares what it provides to the core.
- [ ] T010 [US1] CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R011 Every tool is served once, in the rm_<group>_<action> scheme.
- [ ] T011 [US1] CONN-REPOSITORY-MANAGER-CONNECTOR-CONTENT-R015 Every hand-written tool states its effect: read, write or destructive.
