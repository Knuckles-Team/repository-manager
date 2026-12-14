from typing import Any, cast

import pytest
from pydantic import ValidationError

from repository_manager.source_changesets.models import (
    ImportPlan,
    ImportReceipt,
    MirrorReceipt,
    MirrorTarget,
)


@pytest.mark.spec("RM-SCM-R001.1")
def test_import_models_round_trip():
    plan = ImportPlan(repo="r", remote="origin", refs=("HEAD",), first_commit="a" * 40)
    receipt = ImportReceipt(
        repo="r",
        first_commit="a" * 40,
        last_commit="b" * 40,
        commits=2,
        changesets=2,
        tree_hash_matches=(True, True),
    )
    for model in (plan, receipt):
        again = type(model).model_validate_json(model.model_dump_json())
        assert again == model and again.digest == model.digest
    with pytest.raises(ValidationError):
        plan.repo = "x"  # frozen
    with pytest.raises(ValidationError):
        ImportPlan(**cast("Any", {"repo": "r", "remote": "o", "extra": "no"}))


@pytest.mark.spec("RM-SCM-R002.1")
def test_mirror_models_round_trip():
    target = MirrorTarget(repo="r", host="gh", remote="mirror", branch="main")
    receipt = MirrorReceipt(
        changeset_id="t" * 40, commit_sha="c" * 40, tree_hash="t" * 40, host="gh"
    )
    for model in (target, receipt):
        assert type(model).model_validate_json(model.model_dump_json()) == model
    with pytest.raises(ValidationError):
        MirrorTarget(repo="r", host="", remote="m", branch="main")
