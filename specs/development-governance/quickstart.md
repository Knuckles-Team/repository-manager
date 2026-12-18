# RM-GOVERNANCE — Quickstart

Run `python -m pytest -q tests/test_gate_ledger.py tests/test_resource_lease.py tests/test_lifecycle_signals.py` for the served proof of the signal rows.

Scenario `RM-GOVERNANCE-R040.4`: record a pass and then a fail for one tree digest in the gate ledger. The counter `rm_gate_flaky_total` rises by one and the outbox holds one `gate.flaky` event with the signature. A second identical pair changes nothing.

Scenario `RM-GOVERNANCE-R040.3`: ask for a heavy lane lease on a host above the load threshold. The governor refuses with `HOST_LOAD_HIGH` and writes no lease.
