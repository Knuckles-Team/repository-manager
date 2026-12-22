# Quickstart: move a version and run a campaign

1. Read the plan without a change: `repository-manager rollout preview scion-sdk 0.19.0`.
2. Commit and validate each dependent without a push: `repository-manager rollout apply scion-sdk 0.19.0`.
3. Push with `--push` when the ledger shows a pass for each row (`RM-RELEASE-R009`, `RM-RELEASE-R018`).
4. Start a scripted change with `repository-manager rollout campaign build-line` (`RM-RELEASE-R034.1`, planned). Read the rows with `EXCEPTION` and their reason codes.
5. For a campaign with a release, read the state of the group before the next one starts (`RM-RELEASE-R034.2`, planned).

Prove it with `uv run pytest tests/test_rollout_propagation.py -q` and, when the campaign exists, `uv run pytest tests/test_rollout_campaign.py -q` (planned).
