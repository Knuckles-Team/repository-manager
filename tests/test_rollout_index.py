"""RM-RELEASE-R026: what the index serves, read with its yanked and pre-release versions."""

from __future__ import annotations

from typing import Any

from repository_manager.rollout_index import fetch_published


def _file(yanked: bool = False) -> dict[str, Any]:
    return {"yanked": yanked, "digests": {"sha256": "a" * 64}}


def test_the_index_reads_the_highest_final_release_and_every_number_taken() -> None:
    document = {
        "info": {"version": "2.5.0", "requires_dist": []},
        "urls": [],
        "releases": {
            "2.4.19": [_file()],
            "2.5.0": [_file()],
            "2.6.0": [_file(yanked=True)],  # yanked: never the highest, never reusable
            "2.7.0rc1": [
                _file()
            ],  # a pre-release: neither the highest nor a number taken
            "2.3.0": [],  # no files: never served
        },
    }
    found, errors = fetch_published(["pkg"], fetch=lambda url: document)
    assert not errors
    got = found["pkg"]
    assert got.top == "2.5.0" and got.highest == "2.5.0"
    assert got.taken == ("2.4.19", "2.5.0", "2.6.0")


def test_a_document_without_the_release_list_knows_only_its_latest() -> None:
    document = {"info": {"version": "1.2.3"}, "urls": []}
    got = fetch_published(["pkg"], fetch=lambda url: document)[0]["pkg"]
    assert got.top == "1.2.3" and got.taken == ("1.2.3",)
