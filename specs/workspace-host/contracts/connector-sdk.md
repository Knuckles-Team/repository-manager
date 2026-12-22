# Connector SDK seam

Provider: scion-sdk SCION-CONNECTOR-CONTROL-R035
Provider: scion-sdk SCION-CONNECTOR-CONTROL-R944
Provider: scion-sdk SCION-CONNECTOR-CONTROL-R050
Provider: scion-sdk SCION-CONNECTOR-CONTROL-R071
Provider: scion-sdk SCION-CONNECTOR-CONTROL-R020
Provider: scion-sdk SCION-CONNECTOR-CONTROL-R902
Provider: scion-sdk SCION-CONNECTOR-CONTROL-R075.2
Provider: scion-sdk SCION-SOURCE-INGEST-R017
Consumer: repository-manager RM-WORKSPACE-HOST-R001.6
Consumer: repository-manager RM-WORKSPACE-HOST-R004.1
Consumer: repository-manager RM-WORKSPACE-HOST-R005.2
Consumer: repository-manager RM-WORKSPACE-HOST-R009.1
Consumer: repository-manager RM-WORKSPACE-HOST-R009.2

The host uses the SDK entry point, tool registration, actor binding, credential provider, ordered progress and ingest declaration. It adds no second server bootstrap.

## Wire shape

The entry point group `scion_sdk.connector` names `glebe-connector`. The SDK registers one tool per public method of `WorkspaceApi`. A tool declares `team.knuckles/requires_actor` in its metadata. A secret reference has the form `env://NAME` or `openbao://path#key` and the provider resolves it for this connector only. A read tool declares its source with `source_meta`, and the server serves the declaration as `connector://resources` with the scopes. Search batches travel as ordered progress notifications.

## Refusal codes

`contract_not_accepted` and `undeclared_nested_value` (ingest). The credential provider denies an out-of-scope reference. The host maps a denied or missing reference to `SECRET_REFERENCE_UNRESOLVED`. The actor binding refuses a call with no acting user, and the host reports it as `WORKSPACE_FORBIDDEN`.

## Authoritative types

`scion_sdk/connector/__init__.py`, `scion_sdk/mcp/actor_binding.py`, `scion_sdk/credentials/provider.py`, `scion_sdk/ingest/source_metadata.py` and `scion_sdk/ingest/contract.py` in the SDK repository.

## Test vectors

The SDK conformance kit (`scion_sdk/testing/conformance.py`) and `packages/workspace-host/tests/test_surface.py` (planned) run against the same declaration.
