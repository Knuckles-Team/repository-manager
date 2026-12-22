# Quickstart: move a version and run a campaign

1. Read the plan without a change: `repository-manager rollout preview scion-sdk 0.19.0`.
2. Commit and validate each dependent without a push: `repository-manager rollout apply scion-sdk 0.19.0`.
3. Push with `--push` when the ledger shows a pass for each row (`RM-RELEASE-R009`, `RM-RELEASE-R018`).
4. Start a scripted change with `repository-manager rollout campaign build-line` (`RM-RELEASE-R034.1`, planned). Read the rows with `EXCEPTION` and their reason codes.
5. For a campaign with a release, read the state of the group before the next one starts (`RM-RELEASE-R034.2`, planned).

Prove it with `uv run pytest tests/test_rollout_propagation.py -q` and, when the campaign exists, `uv run pytest tests/test_rollout_campaign.py -q` (planned).
# RM-RELEASE — Quickstart

Run `python -m pytest -q tests/test_lifecycle_signals.py tests/test_forge_webhook.py tests/test_signal_outbox.py` for the served proof of the signal rows.

Scenario `RM-RELEASE-R033.5`: queue one lifecycle event while the ingress refuses it. The outbox keeps the entry and `rm_signal_outbox_depth` is 1. When the ingress accepts it, the entry leaves and the depth is 0.
