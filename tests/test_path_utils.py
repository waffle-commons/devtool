"""Tests for devtool.utils.path_utils — ignore-dir matching and source collection.

Regression coverage for Tier-0 Task T0.3: the previous implementation matched
``_IGNORE_DIRS`` against absolute-path components, which caused every file
under macOS ``tmp_path`` (``/private/var/folders/...``) to be skipped because
the path contained the segment ``var``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from devtool.utils.path_utils import (
    _IGNORE_DIRS,
    is_ignored_path,
    join_source_files,
    list_source_files,
    real_path,
    split_strays,
)

# ── is_ignored_path ──────────────────────────────────────────────────────────


class TestIsIgnoredPath:
    """Regression suite for absolute- vs relative-part matching."""

    def test_ignored_when_relative_part_matches(self, tmp_path: Path) -> None:
        """A directory component RELATIVE to root that is in _IGNORE_DIRS is ignored."""
        nested = tmp_path / "vendor" / "lib.py"
        assert is_ignored_path(nested, tmp_path) is True

    def test_not_ignored_when_match_only_in_absolute_prefix(
        self, tmp_path: Path
    ) -> None:
        """A match in the absolute prefix of *root* (e.g. ``/var/folders/...``)
        does NOT cause *path* to be skipped — only relative parts are inspected."""
        # tmp_path on macOS is /private/var/folders/.../pytest-N/... — its
        # absolute parts contain "var", which used to wrongly skip every file.
        leaf = tmp_path / "hello.py"
        assert is_ignored_path(leaf, tmp_path) is False

    def test_ignored_when_var_appears_inside_project_root(self, tmp_path: Path) -> None:
        """``var/cache`` inside the scanned project IS ignored (Symfony-style)."""
        nested = tmp_path / "var" / "cache" / "container.php"
        assert is_ignored_path(nested, tmp_path) is True

    def test_not_ignored_for_plain_source_path(self, tmp_path: Path) -> None:
        nested = tmp_path / "src" / "module" / "main.py"
        assert is_ignored_path(nested, tmp_path) is False

    def test_dotvenv_and_devtool_are_in_ignore_set(self) -> None:
        """Sanity: the consolidated ignore set contains the items previously
        kept only inside ``rag_service`` (``venv``, ``.devtool``)."""
        assert "venv" in _IGNORE_DIRS
        assert ".devtool" in _IGNORE_DIRS
        assert ".venv" in _IGNORE_DIRS

    def test_path_outside_root_falls_back_to_absolute_parts(
        self, tmp_path: Path
    ) -> None:
        """If *path* is not under *root*, fall back to inspecting its own parts."""
        other = Path("/some/other/vendor/lib.py")
        assert is_ignored_path(other, tmp_path) is True


# ── list_source_files, join_source_files ─────────────────────────────────────


class TestSourceFiles:
    def test_collects_python_file_in_tmp_path(self, tmp_path: Path) -> None:
        """Smoke test: a .py file under tmp_path is reachable (regression for T0.3)."""
        (tmp_path / "hello.py").write_text("print('hi')")

        output = join_source_files(list_source_files(tmp_path))

        assert output == f"### File: {tmp_path / 'hello.py'}\nprint('hi')"

    def test_skips_vendor_subdirectory(self, tmp_path: Path) -> None:
        (tmp_path / "src.py").write_text("ok = True")
        vendor = tmp_path / "vendor"
        vendor.mkdir()
        (vendor / "lib.py").write_text("vendored = True")

        assert list_source_files(tmp_path) == [tmp_path / "src.py"]

    def test_only_source_files_in_order(self, tmp_path: Path) -> None:
        for name in ("b.PY", "a.ts", "notes.md", "data.bin"):
            (tmp_path / name).write_text(name)
        (tmp_path / "folder.py").mkdir()

        files = list_source_files(tmp_path)

        assert [file.name for file in files] == ["a.ts", "b.PY"]

    def test_a_file_that_cannot_be_read_is_left_out(self, tmp_path: Path) -> None:
        (tmp_path / "a.py").write_text("x = 1")

        output = join_source_files([tmp_path / "gone.py", tmp_path / "a.py"])

        assert output == f"### File: {tmp_path / 'a.py'}\nx = 1"


# ── real_path ────────────────────────────────────────────────────────────────


def test_links_out_of_a_repository(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    folder = root / "src"
    folder.mkdir(parents=True)
    for file in (tmp_path / "private.py", root / "b.py", folder / "a.py"):
        file.write_text("x = 1")
    (folder / "out.py").symlink_to(tmp_path / "private.py")
    (folder / "up.py").symlink_to("../b.py")
    (folder / "gone.py").symlink_to("missing")
    names = ("a.py", "out.py", "up.py", "gone.py")
    files = [folder / name for name in names]
    # Without a repository, only the folder itself is known to belong to it.
    assert split_strays(files, folder) == ([files[0], files[3]], files[1:3])
    (root / ".git").mkdir()
    assert split_strays(files, folder) == ([files[0], *files[2:]], [files[1]])


def test_links_are_followed(tmp_path: Path) -> None:
    (tmp_path / "folder").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "folder")
    for name in ("a.py", "new/b.py"):  # they do not have to exist
        assert real_path(tmp_path / "link" / name) == tmp_path / "folder" / name


def test_links_that_lead_to_each_other(tmp_path: Path) -> None:
    (tmp_path / "a").symlink_to(tmp_path / "b")
    (tmp_path / "b").symlink_to(tmp_path / "a")
    assert real_path(tmp_path / "a").parent == tmp_path


def test_an_older_python_refuses_such_links(tmp_path: Path, mocker: Any) -> None:
    mocker.patch.object(Path, "resolve", side_effect=RuntimeError("Symlink loop"))
    assert real_path(tmp_path / "a") == tmp_path / "a"
