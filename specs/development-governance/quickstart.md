# RM-GOVERNANCE — Quickstart

Run the served proof of the provisioning rows from the repository root once they are built:

```text
uv run pytest tests/test_environment_provision.py -q
```

The tests call `rm_workspace` with the actions `provision` and `deprovision` against temporary repositories. They check the receipt, the refusal for a root outside or overlapping the partition, and the refusal to remove a workspace that is dirty, unpushed, stashed or leased. The rows `RM-GOVERNANCE-R038` and `RM-GOVERNANCE-R039` are proven by them.
