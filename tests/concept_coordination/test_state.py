"""Prove the local state mirror cannot silently drift from RMDD-16's authority.

Skips (with a named reason, never a silent pass) when
``scion_sdk.governance.concept_reservation`` is not importable — which
is the real state of ``scion-sdk`` ``main`` as of this lane. The moment
that module lands on both repositories' ``main`` branches, this test starts
asserting real equality instead of skipping.
"""

from __future__ import annotations
