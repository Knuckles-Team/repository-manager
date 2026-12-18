# Seam: release candidate machine

Provider: pipelines PIPE-RELEASE-R035.1
Consumer: repository-manager RM-RELEASE-R030

## Wire shape

The consumer runs `pipelines-hook release-state advance --record R --event E` with `--evidence`, `--signer`, `--reason` and the exact files where the event needs them, and reads the state with `release-state show`. Success prints `release-state: <STATE>`. A refusal prints `release-state: REFUSED <CODE>: <text>`, exits 1 and leaves the record untouched. The record is a schema 2 JSON file; the consumer reads only its `state`. The candidate states are BUILT, SMOKING, EVIDENCED, SIGNED_OFF, PUBLISHING, PUBLISHED, FAILED, WITHDRAWN and SUPERSEDED; `interrupt` returns PUBLISHING to SIGNED_OFF. The consumer sends `begin_publish` and `interrupt` only for a publication it started.

## Refusal codes

The consumer maps any refusal of the provider to `CANDIDATE_REFUSED` carrying the provider code and text, for example `NOT_SIGNED_OFF`, `SIGN_OFF_STALE`, `NOT_TESTED_BYTES` and `ILLEGAL_TRANSITION`.

## Authoritative types

`candidate_machine.TABLE` and `candidate_machine.Refusal` in the pipelines `pipelines_hooks/release/candidate_machine.py`; `Facts` and `PACKAGE_TABLE` in `repository_manager/release_train/machine.py`.

## Test vectors

`tests/test_release_train_service.py::test_the_candidate_driver_calls_the_hook_cli_and_maps_a_refusal` holds the consumer-side vectors.
