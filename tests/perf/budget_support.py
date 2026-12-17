"""Timing helpers of the workspace checkout budgets."""

from __future__ import annotations

import math
import resource
import time
from collections.abc import Callable


def p95(samples: list[float]) -> float:
    """The 95th percentile by the nearest-rank method."""
    ordered = sorted(samples)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def timed(call: Callable[[], object]) -> float:
    """Seconds one call takes."""
    start = time.perf_counter()
    call()
    return time.perf_counter() - start


def peak_growth_mib(before_kib: int) -> float:
    """Growth of the process peak resident size since ``before_kib``, in MiB."""
    return (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before_kib) / 1024


def peak_kib() -> int:
    """The process peak resident size so far, in KiB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
