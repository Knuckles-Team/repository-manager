"""RM-SCM-R004: one migration wave step for one repository.

The entry criteria of the wave are passed in by the caller as a mapping of
criterion name to whether it holds; the step refuses before any import when one
does not. The primary side is recorded in the returned receipt only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from scion_sdk.source.client import SourceClient

from repository_manager.history_identity.discovery import GitRunner
from repository_manager.source_changesets.importer import import_history
from repository_manager.source_changesets.models import (
    ImportPlan,
    MirrorTarget,
    SourceChangesetRefused,
    WaveReceipt,
    WaveRefusal,
)


def _require_entry_criteria(wave: str, criteria: Mapping[str, bool]) -> None:
    unmet = sorted(name for name, holds in criteria.items() if not holds)
    if unmet or not criteria:
        raise SourceChangesetRefused(
            WaveRefusal.WAVE_ENTRY_UNMET,
            f"wave {wave}: unmet entry criteria: {', '.join(unmet) or 'none declared'}",
        )


async def wave_step(
    *,
    wave: str,
    plan: ImportPlan,
    entry_criteria: Mapping[str, bool],
    client: SourceClient,
    repo_path: Path,
    runner: GitRunner,
    mirrors: Sequence[MirrorTarget] = (),
    reverse: bool = False,
) -> WaveReceipt:
    """Move one repository to engine-primary, or back to git-primary."""
    if reverse:
        return WaveReceipt(
            wave=wave,
            repo=plan.repo,
            primary="git",
            import_digest=None,
            mirror_hosts=(),
        )
    _require_entry_criteria(wave, entry_criteria)
    imported = await import_history(
        plan, client=client, repo_path=repo_path, runner=runner
    )
    # Enabling the mirror sync records its targets on the receipt: every later
    # landing of this repository is exported through ``mirror_changeset`` to them.
    return WaveReceipt(
        wave=wave,
        repo=plan.repo,
        primary="engine",
        import_digest=imported.digest,
        mirror_hosts=tuple(m.host for m in mirrors),
    )
