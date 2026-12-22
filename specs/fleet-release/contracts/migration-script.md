# Seam: migration script and proof receipt

Provider: scion-sdk SCION-CONNECTOR-BUILDER-R061.6
Provider: scion-sdk SCION-CONNECTOR-BUILDER-R062.4
Provider: scion-sdk SCION-CONNECTOR-CONTROL-R964.1
Consumer: repository-manager RM-RELEASE-R034.1
Consumer: repository-manager RM-RELEASE-R034.3

## Wire shape

The campaign runs `scion-connector tool codemod <repo>` in a worktree. The command prints one verdict for each part, `AUTO`, `EXCEPTION` or `CLEAN`, and for `EXCEPTION` the file, line and reason code. With `--prove` it writes one receipt in JSON: the commit before, the digest of the change, the SDK version, the verdict of each proof and the list of accepted differences with their kind.

## Refusal codes

- `EXCEPTION` with its reason codes becomes a row of the ledger; the repository stays unchanged.
- `PROOF_*` stops the campaign (`CAMPAIGN_STOPPED`).

## Authoritative types

`scion_sdk/connector_builder/migration_proof.py` (new, scion-sdk) holds the receipt. `repository_manager/rollout_groups.py` (new) reads it.

## Test vectors

`tests/test_rollout_campaign.py` (new) uses a fake script that prints each verdict and writes each receipt.
