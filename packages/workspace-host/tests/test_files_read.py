"""List, stat and ranged reads."""

from __future__ import annotations

import hashlib

from glebe_connector import files
from glebe_connector.errors import FILE_NOT_FOUND, PATH_ESCAPE
from support import hosts


# spec: RM-WORKSPACE-HOST-R002.1
def a_listing_pages_at_1000_entries(api, workspace, root):
    for number in range(2500):
        (root / f"f{number:05d}.txt").write_text("x")
    names: list[str] = []
    sizes: list[int] = []
    cursor = None
    while True:
        page = api.files_list(workspace.id, "", cursor)
        sizes.append(len(page.entries))
        names.extend(e.name for e in page.entries)
        cursor = page.next_cursor
        if cursor is None:
            break
    assert sizes == [1000, 1000, 500]
    assert names == sorted(names) and len(set(names)) == 2500
    assert (
        hosts.refusal_code(lambda: api.files_list(workspace.id, "nope"))
        == FILE_NOT_FOUND
    )
    assert (
        hosts.refusal_code(lambda: api.files_list(workspace.id, "../x")) == PATH_ESCAPE
    )


# spec: RM-WORKSPACE-HOST-R002.1
def stat_and_range_read_agree_with_rev(api, workspace, root):
    body = "hello world, héllo wörld"
    (root / "a.txt").write_text(body, encoding="utf-8")
    raw = body.encode("utf-8")
    expected = hashlib.sha256(raw).hexdigest()
    entry = api.files_stat(workspace.id, "a.txt")
    whole = api.files_read(workspace.id, "a.txt")
    assert entry.rev == whole.rev == expected
    assert entry.kind == "file" and entry.size == len(raw)
    assert whole.content == body and whole.next_offset is None and not whole.binary
    part = api.files_read(workspace.id, "a.txt", offset=6, length=5)
    assert part.content == "world" and part.rev == expected and part.next_offset == 11
    cut = api.files_read(
        workspace.id, "a.txt", offset=0, length=raw.index("é".encode()) + 1
    )
    assert cut.content == "hello world, h" and cut.next_offset == len("hello world, h")
    listed = {e.name: e for e in api.files_list(workspace.id).entries}
    assert listed["a.txt"].rev == expected
    (root / "a.txt").write_text("changed")
    assert (
        api.files_stat(workspace.id, "a.txt").rev
        == hashlib.sha256(b"changed").hexdigest()
    )
    assert files.stat_path(str(root), "").kind == "dir"
    assert (
        hosts.refusal_code(lambda: api.files_read(workspace.id, "missing"))
        == FILE_NOT_FOUND
    )


# spec: RM-WORKSPACE-HOST-R002.1
def credential_paths_carry_a_secret_hint(api, workspace, root):
    hinted = [".env", ".env.local", "server.pem", "tls.key", "id_ed25519"]
    plain = ["main.py", "README.md", "environment.txt", "keyboard.txt"]
    for name in hinted + plain:
        (root / name).write_text("x")
    listed = {e.name: e.secret_hint for e in api.files_list(workspace.id).entries}
    assert [n for n in hinted if not listed[n]] == []
    assert [n for n in plain if listed[n]] == []
    assert api.files_stat(workspace.id, ".env").secret_hint is True
    assert api.files_stat(workspace.id, "main.py").secret_hint is False
