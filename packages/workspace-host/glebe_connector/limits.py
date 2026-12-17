"""Size limits and the binary sniff (``RM-WORKSPACE-HOST-R002.4``)."""

from __future__ import annotations

from glebe_connector.errors import FILE_TOO_LARGE, Refusal
from glebe_connector.settings import Settings

TEXT_MAX = 10 * 1024 * 1024
HARD_MAX = 100 * 1024 * 1024
CHUNK = 1024 * 1024
SNIFF = 8192


def check_size(settings: Settings, op: str, size: int) -> None:
    """Refuse a read over ``hard_max`` or a write over ``text_max``; the text names sizes only."""
    if op == "write" and size > settings.text_max:
        raise Refusal(
            FILE_TOO_LARGE, f"write of {size} bytes exceeds {settings.text_max}"
        )
    if op == "read" and size > settings.hard_max:
        raise Refusal(
            FILE_TOO_LARGE, f"read of {size} bytes exceeds {settings.hard_max}"
        )


def looks_binary(head: bytes) -> bool:
    """A NUL byte in the sniffed head marks binary content."""
    return b"\x00" in head
