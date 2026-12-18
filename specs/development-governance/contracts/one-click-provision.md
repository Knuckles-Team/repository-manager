# Seam: the repository-manager step of one-click provisioning

Provider: repository-manager RM-GOVERNANCE-R038
Provider: repository-manager RM-GOVERNANCE-R039
Provider: medulla MEDULLA-MACHINE-R012
Provider: medulla MEDULLA-PLACEMENT-R700.7
Consumer: arbora ARBORA-DEPLOY-R605

## Wire shape

Arbora applies the confirmed step graph with governed fleet calls. A step to repository-manager is one call of the tool `rm_workspace`. `provision` carries `yml_path` (the workspace manifest reference), `environment`, `environment_root`, `partition_roots` and `selector`, and returns a receipt with `root`, `repositories` and `worktree_root`; it carries no credential. `deprovision` carries `environment`, `environment_root` and `partition_roots` and returns `removed` or `absent`. The partition roots come from the plan the engine sealed (one engine per environment, a reserve per host).

## Refusal codes

`DEV_ROOT_OUTSIDE_PARTITION` (the root is not inside its environment's partition or overlaps another), `WORKSPACE_REMOVAL_UNPROVEN` (the workspace holds unpushed, dirty, stashed or leased work, or is not a provisioned root), `PROVISION_REQUEST_INVALID`, `PROVISION_SELECTOR_UNKNOWN`, `PROVISION_BUSY`, `PROVISION_CLONE_FAILED` and `PROVISION_TARGET_CONFLICT`.

## Authoritative types

`ProvisionReceipt`, `ProvisionedRepository` and `RemovalFinding` in `repository_manager/environment_partition.py` and `repository_manager/repository_manager.py` (planned).

## Test vectors

`tests/test_environment_provision.py` (planned) holds the receipt, the partition refusals and the removal proof against local bare repositories.
