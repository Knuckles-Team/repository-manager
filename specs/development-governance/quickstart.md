# RM-GOVERNANCE — Quickstart

Run the served proof of the provisioning rows from the repository root once they are built:

```text
uv run pytest tests/governance/test_workspace_provision.py -q
```

The test calls `rm_workspace` with the methods `provision` and `deprovision` against temporary repositories, checks the receipt, the refusal for a root outside the partition and the refusal to remove unmerged work. The planned rows `RM-GOVERNANCE-R038` and `RM-GOVERNANCE-R039` are proven by it.
