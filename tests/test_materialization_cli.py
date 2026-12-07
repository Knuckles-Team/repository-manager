"""RM-MATERIALIZE-R001: the materialize CLI verb.

The verb is one row of marshalling: it reads the JSON request document, drives
the shared request core (``materialization.wiring.run_materialize``) and prints
the receipt. These tests wire a real disposable repository through the
service with the fake ports, exactly as ``tests/materialization`` does, and
inject the composed service so the verb's own code is what is under test.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from repository_manager.cli_commands.materialization import run_materialize_cli
from tests.materialization.test_service import (
    _approval,
    _make_patch,
    _proposal,
    _repo,
    _service,
)

pytestmark = pytest.mark.spec("RM-MATERIALIZE-R001")

FAR_FUTURE = datetime.now(UTC) + timedelta(days=365)


def _request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    repo = _repo(tmp_path, monkeypatch)
    patch = _make_patch(
        repo, tmp_path, {"allowed.txt": "changed\n"}, label="cli"
    )
    proposal = _proposal(repo, patch_text=patch, expires_at=FAR_FUTURE)
    approval = _approval(
        proposal, issued_at=datetime.now(UTC), expires_at=FAR_FUTURE
    )
    document = {
        "proposal": json.loads(proposal.model_dump_json()),
        "approval": json.loads(approval.model_dump_json()),
    }
    request = tmp_path / "request.json"
    request.write_text(json.dumps(document), encoding="utf-8")
    return repo, request


def test_materialize_verb_returns_the_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo, request = _request(tmp_path, monkeypatch)
    service, _ = _service(repo, gate=lambda path: True)
    args = SimpleNamespace(materialize=str(request), repo_path=str(repo.parent))

    code = run_materialize_cli(args, service=service)

    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["state"] == "queued"
    assert payload["proposal_id"] == "proposal-1"
    assert payload["queue_accepted"] is True
    assert payload["commit_sha"]


def test_materialize_verb_refuses_an_invalid_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo, _ = _request(tmp_path, monkeypatch)
    service, _ = _service(repo, gate=lambda path: True)
    request = tmp_path / "invalid.json"
    request.write_text(
        json.dumps({"proposal": {}, "approval": {}}), encoding="utf-8"
    )
    args = SimpleNamespace(materialize=str(request), repo_path=str(repo.parent))

    assert run_materialize_cli(args, service=service) == 1
    payload = json.loads(capsys.readouterr().out)
    assert "invalid" in payload["refused"]
