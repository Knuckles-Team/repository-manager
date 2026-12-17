"""Create, delete, rename and move."""

from __future__ import annotations

from glebe_connector.errors import FILE_CONFLICT, FILE_NOT_FOUND, PATH_ESCAPE
from support import hosts


# spec: RM-WORKSPACE-HOST-R002.5
def create_is_exclusive(api, workspace, root):
    made = api.files_create(workspace.id, "new.txt", "c-1", content="hello")
    assert made.kind == "file" and made.size == 5
    assert (root / "new.txt").read_text() == "hello"
    assert api.files_create(workspace.id, "new.txt", "c-1", content="hello") == made
    assert (
        hosts.refusal_code(lambda: api.files_create(workspace.id, "new.txt", "c-2"))
        == FILE_CONFLICT
    )
    folder = api.files_create(workspace.id, "pkg", "c-3", kind="dir")
    assert folder.kind == "dir" and (root / "pkg").is_dir()
    assert (
        hosts.refusal_code(
            lambda: api.files_create(workspace.id, "pkg", "c-4", kind="dir")
        )
        == FILE_CONFLICT
    )
    assert (
        hosts.refusal_code(
            lambda: api.files_create(workspace.id, "no/such/new.txt", "c-5")
        )
        == FILE_NOT_FOUND
    )
    assert (
        hosts.refusal_code(lambda: api.files_create(workspace.id, "../out.txt", "c-6"))
        == PATH_ESCAPE
    )


# spec: RM-WORKSPACE-HOST-R002.5
def deleting_a_non_empty_directory_needs_recursive(api, workspace, root):
    (root / "tree" / "deep").mkdir(parents=True)
    (root / "tree" / "a.txt").write_text("a")
    (root / "tree" / "deep" / "b.txt").write_text("b")
    assert (
        hosts.refusal_code(lambda: api.files_delete(workspace.id, "tree", "d-1"))
        == FILE_CONFLICT
    )
    assert (root / "tree" / "a.txt").exists()
    removed = api.files_delete(workspace.id, "tree", "d-2", recursive=True)
    assert sorted(removed.removed) == [
        "tree",
        "tree/a.txt",
        "tree/deep",
        "tree/deep/b.txt",
    ]
    assert not (root / "tree").exists()
    (root / "empty").mkdir()
    assert api.files_delete(workspace.id, "empty", "d-3").removed == ["empty"]
    (root / "one.txt").write_text("1")
    assert api.files_delete(workspace.id, "one.txt", "d-4").removed == ["one.txt"]
    assert (
        hosts.refusal_code(lambda: api.files_delete(workspace.id, "one.txt", "d-5"))
        == FILE_NOT_FOUND
    )
    assert (
        hosts.refusal_code(lambda: api.files_delete(workspace.id, "", "d-6"))
        == PATH_ESCAPE
    )


# spec: RM-WORKSPACE-HOST-R002.5
def rename_stays_inside_the_root_and_refuses_an_existing_target(api, workspace, root):
    (root / "a.txt").write_text("a")
    (root / "b.txt").write_text("b")
    (root / "dir").mkdir()
    moved = api.files_rename(workspace.id, "a.txt", "dir/a2.txt", "r-1")
    assert moved.name == "a2.txt" and (root / "dir" / "a2.txt").read_text() == "a"
    assert not (root / "a.txt").exists()
    assert (
        hosts.refusal_code(
            lambda: api.files_rename(workspace.id, "b.txt", "dir/a2.txt", "r-2")
        )
        == FILE_CONFLICT
    )
    assert (root / "b.txt").read_text() == "b"
    assert (
        hosts.refusal_code(
            lambda: api.files_rename(workspace.id, "b.txt", "../b.txt", "r-3")
        )
        == PATH_ESCAPE
    )
    assert (
        hosts.refusal_code(
            lambda: api.files_rename(workspace.id, "/etc/passwd", "x", "r-4")
        )
        == PATH_ESCAPE
    )
    assert (
        hosts.refusal_code(
            lambda: api.files_rename(workspace.id, "missing", "x", "r-5")
        )
        == FILE_NOT_FOUND
    )
    assert (
        hosts.refusal_code(
            lambda: api.files_rename(workspace.id, "dir", "dir/inner", "r-6")
        )
        == FILE_CONFLICT
    )
