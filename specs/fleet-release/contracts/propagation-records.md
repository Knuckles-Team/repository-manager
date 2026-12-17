# Seam: propagation records in the graph store

Provider: medulla MEDULLA-SDLC-R002.3 (`RecordRelease`, `RecordDeployment`), MEDULLA-SDLC-R003 (gate verdicts)
Consumer: repository-manager RM-RELEASE-R022

## Wire shape

Each step of a propagation answers with one typed receipt (`StepReceipt` in `repository_manager/rollout_ops.py`): step, package, version, repository, state, commit, digest, command digest, exit status, time and, on failure, the cause. A job runner submits a typed request (`StepRequest`) and holds the receipt.

| Receipt | Held by |
|---------|---------|
| `commit`: the validated commit of the repository | `SubmitChangeset` (served in 3.3.5) |
| `release`: repository, version, git ref, changeset head, artifact digests | `RecordRelease` (served in 3.3.5) |
| `image`: the image digest the deployment resolves to the release | `RecordDeployment` (served in 3.3.5) |
| `validate`: the verdict of the repository's own tests on the commit | `RecordGateVerdict` (not served in 3.3.5; part of the 3.3.6 train) |
| `push`, `publish`: refs and index state | no record kind; the release record's git ref and digests carry them |

## Refusal codes

`RELEASE_HEAD_UNKNOWN`, `RELEASE_VERSION_TAKEN`, `RELEASE_SEALED` and `INVALID_ARGUMENT` are the provider's; the consumer refuses a step whose receipt is not bound to the commit it applies to.

## Authoritative types

`StepRequest` and `StepReceipt` in `repository_manager/rollout_ops.py`.

## Test vectors

`tests/test_rollout_propagation.py::test_each_step_runs_alone_and_answers_with_a_typed_receipt`.
