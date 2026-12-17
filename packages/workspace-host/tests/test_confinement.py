"""Every path stays inside the workspace root."""

from __future__ import annotations

import os

from glebe_connector import confinement
from glebe_connector.errors import PATH_ESCAPE
from support import hosts


# spec: RM-WORKSPACE-HOST-R002.3
def dotdot_and_absolute_paths_are_refused(api, workspace, root):
    bad = [
        "../x",
        "a/../../x",
        "/etc/passwd",
        "a/b/../../../c",
        "nul\x00byte",
        "..",
        "/",
    ]
    for path in bad:
        assert (
            hosts.refusal_code(lambda p=path: api.files_stat(workspace.id, p))
            == PATH_ESCAPE
        )
        assert (
            hosts.refusal_code(lambda p=path: api.files_read(workspace.id, p))
            == PATH_ESCAPE
        )
        assert (
            hosts.refusal_code(lambda p=path: api.files_list(workspace.id, p))
            == PATH_ESCAPE
        )
        assert (
            hosts.refusal_code(
                lambda p=path: api.files_write(workspace.id, p, "x", "none", "k")
            )
            == PATH_ESCAPE
        )
    assert (
        hosts.refusal_code(lambda: confinement.confine(str(root), "../x"))
        == PATH_ESCAPE
    )


# spec: RM-WORKSPACE-HOST-R002.3
def a_symlink_out_of_the_root_is_never_followed(tmp_path, api, workspace, root):
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("outside content")
    (root / "real.txt").write_text("inside content")
    os.symlink(secret, root / "abs-link")
    os.symlink("../../../" + "/".join(secret.parts[-3:]), root / "rel-link")
    os.symlink(outside, root / "dir-link")
    os.symlink("real.txt", root / "inward")
    os.symlink(root / "real.txt", root / "inward-abs")

    for link in ("abs-link", "rel-link", "dir-link/secret.txt"):
        assert (
            hosts.refusal_code(lambda p=link: api.files_read(workspace.id, p))
            == PATH_ESCAPE
        )
        assert (
            hosts.refusal_code(
                lambda p=link: api.files_write(workspace.id, p, "pwn", "none", "k-" + p)
            )
            == PATH_ESCAPE
        )
    assert (
        hosts.refusal_code(lambda: api.files_list(workspace.id, "dir-link"))
        == PATH_ESCAPE
    )
    assert secret.read_text() == "outside content"
    assert sorted(p.name for p in outside.iterdir()) == ["secret.txt"]

    listed = {e.name: e for e in api.files_list(workspace.id).entries}
    assert listed["abs-link"].kind == "symlink" and listed[
        "abs-link"
    ].link_target == str(secret)
    assert listed["dir-link"].kind == "symlink"
    assert listed["inward"].kind == "file" and listed["inward-abs"].kind == "file"
    assert api.files_read(workspace.id, "inward").content == "inside content"
    assert api.files_read(workspace.id, "inward-abs").content == "inside content"

    api.files_rename(workspace.id, "abs-link", "moved-link", "r-1")
    assert os.path.islink(root / "moved-link") and secret.exists()
    api.files_delete(workspace.id, "dir-link", "d-1")
    assert (
        not os.path.lexists(root / "dir-link")
        and secret.read_text() == "outside content"
    )


# spec: RM-WORKSPACE-HOST-R002.3
def a_directory_swapped_for_a_symlink_stays_inside(tmp_path, root, monkeypatch):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "file.txt").write_text("outside")
    (root / "sub").mkdir()
    (root / "sub" / "file.txt").write_text("inside")
    real_stat = os.stat
    swapped: list[bool] = []

    def swapping_stat(path, *args, **kwargs):
        result = real_stat(path, *args, **kwargs)
        if path == "sub" and not swapped:
            swapped.append(True)
            os.rename(root / "sub", root / "sub-moved")
            os.symlink(outside, root / "sub")
        return result

    monkeypatch.setattr(confinement.os, "stat", swapping_stat)
    assert (
        hosts.refusal_code(lambda: confinement.confine(str(root), "sub/file.txt"))
        == PATH_ESCAPE
    )
    monkeypatch.undo()
    assert swapped == [True]
    assert (outside / "file.txt").read_text() == "outside"
    assert (
        hosts.refusal_code(lambda: confinement.confine(str(root), "sub/file.txt"))
        == PATH_ESCAPE
    )
    with confinement.confine(str(root), "sub-moved/file.txt") as inside:
        assert inside.exists and inside.rel == "sub-moved/file.txt"
