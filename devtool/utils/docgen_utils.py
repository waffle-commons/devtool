"""The Diátaxis document types."""

from enum import Enum

# Human-readable labels for display/folder names
DOC_TYPE_LABELS: dict[str, str] = {
    "tutorial": "Tutorial",
    "howto": "How-to Guide",
    "reference": "Reference",
    "explanation": "Explanation",
}

ALL_DOC_TYPES: list[str] = ["tutorial", "howto", "reference", "explanation"]


class DocType(str, Enum):
    tutorial = "tutorial"
    howto = "howto"
    reference = "reference"
    explanation = "explanation"
