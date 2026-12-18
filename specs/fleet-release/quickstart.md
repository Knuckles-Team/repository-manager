# RM-RELEASE — Quickstart

Run `python -m pytest -q tests/test_lifecycle_signals.py tests/test_forge_webhook.py tests/test_signal_outbox.py` for the served proof of the signal rows.

Scenario `RM-RELEASE-R033.5`: queue one lifecycle event while the ingress refuses it. The outbox keeps the entry and `rm_signal_outbox_depth` is 1. When the ingress accepts it, the entry leaves and the depth is 0.
