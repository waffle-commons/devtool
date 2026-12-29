"""Tests for devtool.utils.docgen_utils module."""

import pytest

from devtool.utils.docgen_utils import ALL_DOC_TYPES, DOC_TYPE_LABELS, DocType

# Mark entire module as slow tests
pytestmark = pytest.mark.slow


class TestDocTypeEnum:
    """Test DocType enum."""

    def test_doc_type_enum_values(self) -> None:
        """Verify all DocType enum values are defined correctly."""
        assert DocType.tutorial.value == "tutorial"
        assert DocType.howto.value == "howto"
        assert DocType.reference.value == "reference"
        assert DocType.explanation.value == "explanation"

    def test_doc_type_enum_is_string_enum(self) -> None:
        """Verify DocType is a string-based enum."""
        assert isinstance(DocType.tutorial, str)
        assert isinstance(DocType.howto, str)


class TestDocTypeLabels:
    """Test documentation labels and constants."""

    def test_doc_type_labels_complete(self) -> None:
        """Verify all doc types have human-readable labels."""
        assert "tutorial" in DOC_TYPE_LABELS
        assert "howto" in DOC_TYPE_LABELS
        assert "reference" in DOC_TYPE_LABELS
        assert "explanation" in DOC_TYPE_LABELS

    def test_doc_type_labels_values(self) -> None:
        """Verify label values are capitalized and descriptive."""
        assert DOC_TYPE_LABELS["tutorial"] == "Tutorial"
        assert DOC_TYPE_LABELS["howto"] == "How-to Guide"
        assert DOC_TYPE_LABELS["reference"] == "Reference"
        assert DOC_TYPE_LABELS["explanation"] == "Explanation"

    def test_all_doc_types_list(self) -> None:
        """Verify ALL_DOC_TYPES contains all four types."""
        assert len(ALL_DOC_TYPES) == 4
        assert set(ALL_DOC_TYPES) == {"tutorial", "howto", "reference", "explanation"}
