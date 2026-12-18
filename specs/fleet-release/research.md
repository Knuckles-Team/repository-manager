# RM-RELEASE — Research

## Grounding

- Row RM-RELEASE-R033.1: run status is read through `repository_manager/forge_status.py:122` (`latest_run_for_ref`).
- Row RM-RELEASE-R033.2: the release state lives in `repository_manager/rollout.py:464` (`Rollout`).
- Cross-repo rows: the alert rules spec of pipelines fixes the signal names and labels (row RM-RELEASE-R033.1).
- Observed (row RM-RELEASE-R033.5): an earlier load alert fired for hours while no agent acted, so the governor reads host load itself and the signals reach an agent through the outbox.

## Assumptions

- A-1: The host metrics exporter runs on every build host with the textfile collector enabled. Status: decided D-1. Decision: the writer needs only a directory path; a host without the collector is a named gap in the row's refusal.
- A-2: The fleet event ingress accepts a source name for this repository. Status: decided D-2. Decision: the writer sends the generic event shape with the source set to the repository name.

## Decisions

- D-1: Export through the textfile collector, not an HTTP endpoint. Reason: the build host must stay light, the collector already scrapes the directory, and a timer-run writer holds no listener or port. Rejected: an HTTP metrics endpoint in the repository manager, which adds a long-lived server and a port to every host.
- D-2: Lifecycle changes are events as well as gauges. Reason: a gauge shows a level, an event starts a triage case at once. Rejected: gauges only, which add up to one scrape interval of delay.

## Gap sweep

- crud: n/a: the writer replaces its own file and edits nothing else
- consumers: RM-RELEASE-R033.1
- config: RM-RELEASE-R033.5
- docs: n/a: the signal names are documented in the alert rules spec of pipelines
- observability: RM-RELEASE-R033.2
- security-privacy: RM-RELEASE-R033.4
- performance: n/a: one small file per minute
- deploy: n/a: the timer unit ships with the package install step of the row
- non-goals: n/a: this family exports signals and does not decide what to do about them

## Contradictions

- same-repo: none found
- cross-repo-index: none found; the names agree with the alert rules spec of pipelines
- constitution: none found
- ecosystem-boundaries: none found; repository-manager owns repositories, worktrees and releases

## Alternatives

- A push gateway. Rejected: it adds a service and loses the host label on restart.
- A separate exporter package. Rejected: one more package to release for one file.

## Review

- Author: spec author lane
- Reviewer: independent spec red-team, 2026-12-18
- R-1: A stuck writer could leave stale gauges that look healthy. Closed by: RM-RELEASE-R033.5
