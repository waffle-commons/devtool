"""How large a text is for a model (RFC 028 §7)."""

import math

# Each model has its own way to count. This suits code, and rather overestimates prose.
CHARACTERS_PER_TOKEN = 3.5


def estimate_tokens(text: str) -> int:
    """Return about how many tokens *text* takes."""
    return math.ceil(len(text) / CHARACTERS_PER_TOKEN)
