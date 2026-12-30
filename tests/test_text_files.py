"""How the files of the user are read."""

from pathlib import Path

import pytest

from devtool.errors import UnreadableFileError
from devtool.utils.text_files import read_document, read_source


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_a_source_is_read_in_its_encoding(tmp_path: Path, encoding: str) -> None:
    file = tmp_path / "a.py"
    file.write_bytes('x = "é"\r\ny = 2\r\n'.encode(encoding))
    assert read_source(file) == 'x = "é"\ny = 2\n'


@pytest.mark.parametrize("encoding", ["latin-1", "cp1252"])
def test_a_source_from_before_utf_8(tmp_path: Path, encoding: str) -> None:
    file = tmp_path / "a.py"
    file.write_bytes('name = "Müller"\rx = 1'.encode(encoding))
    assert read_source(file) == 'name = "Müller"\nx = 1'


def test_a_source_that_is_no_text(tmp_path: Path) -> None:
    file = tmp_path / "a.py"
    file.write_bytes(b"\x89PNG\x81")
    assert read_source(file) == "‰PNG\ufffd"
    file.write_bytes(b"")
    assert read_source(file) == ""


@pytest.mark.parametrize("encoding", ["latin-1", "utf-16"])
def test_a_document_is_only_read_as_it_is(tmp_path: Path, encoding: str) -> None:
    file = tmp_path / "a.md"
    file.write_text("Zoé", encoding="utf-8")
    assert read_document(file) == "Zoé"
    file.write_bytes("Zoé".encode(encoding))
    with pytest.raises(UnreadableFileError, match="a.md: it is not a text in UTF-8"):
        read_document(file)


@pytest.mark.parametrize("read", [read_source, read_document])
def test_a_file_that_is_none(tmp_path: Path, read: object) -> None:
    assert callable(read)
    with pytest.raises(UnreadableFileError, match="missing: No such file"):
        read(tmp_path / "missing")
    with pytest.raises(UnreadableFileError, match="Is a directory"):
        read(tmp_path)
