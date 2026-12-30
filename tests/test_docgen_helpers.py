"""Tests for devtool.commands._docgen_helpers — one document of Complete Mode."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from devtool import errors
from devtool.commands._docgen_helpers import run_single_docgen

from .llm_fakes import answer, failing
from .terminal import has_path


@pytest.fixture
def docgen_stream(mocker) -> MagicMock:
    """Stand for the model. It answers with a document unless a test says otherwise."""
    service = mocker.patch("devtool.commands._docgen_helpers.get_generation_service")
    stream: MagicMock = service.return_value.docgen_stream
    stream.return_value = answer("\n\n # Guide\n\nContent. \n", thinking="hmm")
    return stream


def _run(output_dir: Path, **changes) -> dict:
    arguments = {
        "type_key": "tutorial",
        "source_code": "def hello(): pass",
        "language": "python",
        "stem": "example",
        "output_dir": output_dir,
        "context_hint": "A payment library",
    }
    return run_single_docgen(**{**arguments, **changes})


def test_shows_and_saves_a_new_document(tmp_path, docgen_stream, capsys):
    path = tmp_path / "tutorial" / "example.md"
    assert _run(tmp_path) == {
        "type": "Tutorial",
        "path": str(path),
        "status": "created",
    }
    assert path.read_text() == "# Guide\n\nContent."
    assert "Content." in capsys.readouterr().out
    docgen_stream.assert_called_once_with(
        source_code="def hello(): pass",
        doc_type="tutorial",
        language="python",
        context_hint="A payment library",
        existing_doc=None,
    )


def test_updates_an_existing_document(tmp_path, docgen_stream):
    path = tmp_path / "howto" / "example.md"
    path.parent.mkdir()
    path.write_text("Old content")
    assert _run(tmp_path, type_key="howto")["status"] == "updated"
    assert docgen_stream.call_args.kwargs["existing_doc"] == "Old content"
    assert path.read_text() == "# Guide\n\nContent."


def test_leaves_a_document_alone_that_it_cannot_read(tmp_path, docgen_stream, capsys):
    folder = tmp_path / "[/docs]"  # Rich would read this as markup
    path = folder / "tutorial" / "example.md"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"R\xe9sum\xe9")  # Latin-1
    assert _run(folder) == {"type": "Tutorial", "path": str(path), "status": "error"}
    assert path.read_bytes() == b"R\xe9sum\xe9"
    assert "Error reading" in capsys.readouterr().err
    docgen_stream.assert_not_called()


def test_an_empty_answer_leaves_the_old_document_alone(tmp_path, docgen_stream):
    path = tmp_path / "tutorial" / "example.md"
    path.parent.mkdir()
    path.write_text("Old content")
    docgen_stream.return_value = failing(errors.EmptyAnswerError("Nothing."))
    assert _run(tmp_path)["status"] == "error"
    assert path.read_text() == "Old content"


@pytest.mark.parametrize("reason", ["length", "window", "content_filter"])
@pytest.mark.parametrize("before", ["Old content, to its end", None])
def test_half_a_document_is_not_saved(tmp_path, docgen_stream, capsys, reason, before):
    path = tmp_path / "tutorial" / "example.md"
    if before:
        path.parent.mkdir()
        path.write_text(before)
    docgen_stream.return_value = answer("# Guide\n\nCont", stop_reason=reason)
    assert _run(tmp_path)["status"] == "error"
    assert (path.read_text() if path.exists() else None) == before
    lost = f"{path} was not written: it would be incomplete."
    assert has_path(capsys.readouterr().out, lost)


@pytest.mark.parametrize(
    "error",
    [
        errors.ContextLengthExceededError,
        errors.EmptyAnswerError,
        errors.ProviderResponseError,
        errors.ProviderTimeout,
        errors.RequestRefusedError,
    ],
)
def test_a_failure_about_this_document_is_shown_and_reported(
    tmp_path, docgen_stream, capsys, error
):
    docgen_stream.return_value = failing(error("Not this one."))
    assert _run(tmp_path) == {
        "type": "Tutorial",
        "path": str(tmp_path / "tutorial" / "example.md"),
        "status": "error",
    }
    assert "Not this one." in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "error",
    [
        errors.AuthenticationError,
        errors.CloudConsentRequired,
        errors.InvalidRequestError,
        errors.ModelNotFoundError,
        errors.ProviderUnavailable,
        errors.QuotaExceededError,
        errors.RateLimitedError,
    ],
)
def test_a_failure_that_every_document_would_have_is_raised(
    tmp_path, docgen_stream, error
):
    docgen_stream.return_value = failing(error("None of them."))
    with pytest.raises(error):
        _run(tmp_path)


def test_a_document_that_cannot_be_saved(tmp_path, docgen_stream, mocker):
    mocker.patch.object(Path, "write_text", side_effect=OSError("Permission denied"))
    assert _run(tmp_path)["status"] == "save error"
