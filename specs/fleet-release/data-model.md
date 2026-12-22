# Data model

## State machine: ReleaseTrain

States: `planned` (first), `running`, `waiting`, `stopped`, `finished`, `cancelled`. `finished` and `cancelled` are final.

| Event | From | To | Guard |
| --- | --- | --- | --- |
| `start` | `planned` | `running` | the order has no cycle |
| `wait` | `running` | `waiting` | a release is not served yet |
| `served` | `waiting` | `running` | the index serves the release |
| `fail` | `running`, `waiting` | `stopped` | none |
| `resume` | `stopped` | `running` | a person starts it again |
| `finish` | `running` | `finished` | every release of the plan is out |
| `cancel` | `planned`, `waiting`, `stopped` | `cancelled` | none |

Every other pair is refused with `TRAIN_TRANSITION_REFUSED`.
