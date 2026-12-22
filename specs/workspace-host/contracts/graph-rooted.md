# Graph-rooted workspace seam

Provider: arbora ARBORA-OPS-R850
Provider: medulla MEDULLA-SCM-R001
Provider: medulla MEDULLA-SCM-R020.1
Consumer: repository-manager RM-WORKSPACE-HOST-R006.1
Consumer: repository-manager RM-WORKSPACE-HOST-R006.2

A graph workspace reads its tree from the virtual checkout stream and submits each save as a draft changeset.

## Wire shape

Read: the door route `/source/checkout` streams directories and then files as NDJSON frames for one repository revision, honours the caller's path access, and resumes from the last acknowledged entry. The host verifies each blob digest.

Write: the host first stores the new content through the blob methods of `MEDULLA-SCM-R001` and gets its digest. It then calls the engine method `SubmitDraft` with `{repo, branch, base_rev, message, reason, spec_rows, files[{path, op, base_blob, proposed_blob, mode}], idempotency_key}`. The request holds digests and never file content. The answer is the `DraftChangeset` or a refusal.

## Refusal codes

`REVISION_NOT_ON_CHAIN` (unknown revision; the endpoint answers `INVALID_ARGUMENT` and the host maps it), `PATH_READ_DENIED` (denied subpath, the stream ends the path with an error frame), `SOURCE_CONFLICT` (the base moved), `PATH_WRITE_DENIED` (no write grant), `CLIENT_UNAVAILABLE` (engine or door unavailable). The host passes each code through unchanged.

## Authoritative types

`arbora/api/http/checkout.py` frames of `ARBORA-OPS-R850`. The `DraftChangeset` record of `MEDULLA-SCM-R020.1`. `packages/workspace-host/glebe_connector/graph_root.py` (planned) is the host side.

## Test vectors

`tests/vectors/graph_checkout.ndjson` and `tests/vectors/draft_submit.json` (planned) hold one stream with a denied path and one accepted and one conflicting draft, each with digests only.
