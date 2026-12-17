# Seam: the repository publishes the host with the manager

Governing spec: [spec.md](../spec.md).

Provider: pipelines PIPE-RELEASE-R019.5
Consumer: repository-manager RM-WORKSPACE-HOST-R010.1

The release workflow reads the declaration `[tool.pipelines] release-packages` of the root `pyproject.toml` and publishes each listed directory as its own distribution, in the listed order. This repository declares `["packages/workspace-host", "."]`: the host `glebe-connector` first, the manager `repository-manager` second. The manager is the repository's own package and creates the release; the host is skipped when its committed version is already on the index.

## Wire shape

`pipelines-hook release-packages --root .` prints one JSON array in publish order with `directory`, `name`, `version`, `root` and `after` for each package.

## Refusal codes

`PACKAGES_INVALID`, `PACKAGES_MISSING`, `PACKAGES_DUPLICATE` and `PACKAGES_ORDER`. The host does not list the manager as a dependency, so the order check never needs the manager before the host.

## Authoritative types

The `Package` record of `pipelines_hooks/release/declared_packages.py` in the pipelines repository.

## Test vectors

`packages/workspace-host/tests/test_boundary.py::the_host_declares_no_dependency_on_the_manager_and_one_connector_entry_point` (planned) holds the declaration and dependency vectors of this repository.
