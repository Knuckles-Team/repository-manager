# Seam: Release artifact set read

Provider: medulla MEDULLA-SDLC-R018.7
Provider: arbora ARBORA-OPS-R070.3
Consumer: repository-manager RM-RELEASE-R010

## Wire shape

The consumer reads the artifact set of one Release from the engine. The answer lists `required` and `optional` targets and, per target, `state` (`complete`, `missing`, `failed` or `optional-absent`), the members `{name, sha256, size}` and a `repeat` field that is `equal` or names the differing member. The consumer never computes completeness itself. It waits by reading again within its bound.

## Refusal codes

`RELEASE_ARTIFACT_SET_INCOMPLETE` while a required target has no passing build for the plan's source revision. `RELEASE_ARTIFACT_DIGEST_DIFFERS` when two passing builds of a target differ.

## Authoritative types

The artifact set read in `specs/development-lifecycle/contracts/release-builders.md` of the medulla repository.

## Test vectors

`tests/test_release_artifact_wait.py` holds the consumer-side vectors with a fake engine.
