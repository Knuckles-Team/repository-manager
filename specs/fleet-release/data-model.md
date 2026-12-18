# RM-RELEASE — Data model

The release train record, schema 1 (`repository_manager/release_train/machine.py`).

| Field | Meaning |
|---|---|
| `schema` | `1` |
| `train_id` | the file name of the record under the state directory |
| `kind` | `release` or `propagation` |
| `state` | PLANNED, ORDERED, RUNNING, COMPLETE or ABORTED |
| `order` | the layers of package ids, set by the `order` event |
| `packages.<id>.state` | WAITING, CANDIDATE, SIGNED_OFF, PUBLISHING, PUBLISHED, INTERRUPTED or FAILED |
| `packages.<id>.version` | the version this train publishes |
| `packages.<id>.needs` | the gating requirements declared by the package: `package`, `spec`, `kind` |
| `history` | one entry per event: `event`, `package`, `from`, `to`, `at` |

A package id is `<ecosystem>:<name>`. Members are the packages whose declared version is not on the index when the train is planned. The candidate record of a package lives beside the train record, in a directory named after the train.
