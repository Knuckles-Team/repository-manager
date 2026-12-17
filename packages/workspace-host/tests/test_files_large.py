"""Large and binary files."""

from __future__ import annotations

import base64
import os

from glebe_connector.errors import FILE_TOO_LARGE
from support import hosts

MIB = 1024 * 1024


# spec: RM-WORKSPACE-HOST-R002.4
def over_10_mib_refuses_a_write(api, workspace, root):
    ok = api.files_write(workspace.id, "edge.txt", "a" * (10 * MIB), "none", "w-1")
    assert ok.size == 10 * MIB
    code = hosts.refusal_code(
        lambda: api.files_write(
            workspace.id, "big.txt", "a" * (10 * MIB + 1), "none", "w-2"
        )
    )
    assert code == FILE_TOO_LARGE
    assert not (root / "big.txt").exists()
    assert (
        hosts.refusal_code(
            lambda: api.files_create(
                workspace.id, "big2.txt", "c-1", content="a" * (10 * MIB + 1)
            )
        )
        == FILE_TOO_LARGE
    )


# spec: RM-WORKSPACE-HOST-R002.4
def over_100_mib_refuses_a_read(api, workspace, root):
    with open(root / "huge.bin", "wb") as handle:
        handle.truncate(100 * MIB + 1)
    try:
        api.files_read(workspace.id, "huge.bin")
    except Exception as refusal:
        assert getattr(refusal, "code", "") == FILE_TOO_LARGE
        assert str(100 * MIB) in str(refusal)
    else:
        raise AssertionError("a read over the hard limit must refuse")
    with open(root / "ok.bin", "wb") as handle:
        handle.truncate(100 * MIB)
    assert api.files_stat(workspace.id, "ok.bin").size == 100 * MIB
    assert (
        api.files_read(workspace.id, "ok.bin", offset=50 * MIB, length=16).binary
        is True
    )


# spec: RM-WORKSPACE-HOST-R002.4
def binary_content_is_detected_and_streamed_in_chunks(api, workspace, root):
    blob = os.urandom(2 * MIB + 500) + b"\x00"
    (root / "blob.bin").write_bytes(b"\x00" + blob)
    original = b"\x00" + blob
    received = b""
    offset: int | None = 0
    chunks = 0
    while offset is not None:
        part = api.files_read(workspace.id, "blob.bin", offset=offset)
        assert part.binary and part.encoding == "base64"
        received += base64.b64decode(part.content)
        chunks += 1
        offset = part.next_offset
    assert received == original and chunks == 3
    (root / "text.txt").write_text("plain")
    assert api.files_read(workspace.id, "text.txt").binary is False
