"""The manual perf run records the host class and its load beside every result."""

from __future__ import annotations

import os
import platform


def pytest_report_header(config: object) -> list[str]:
    """Name the host and its load, so a number is read against the machine that made it."""
    load = " ".join(f"{value:.2f}" for value in os.getloadavg())
    return [
        f"perf host: {platform.node()} {platform.machine()} cpus={os.cpu_count()}",
        f"perf load average (1, 5, 15 min) before the run: {load}",
    ]
