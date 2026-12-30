"""How much text a model can read at once (RFC 028 §7). Everything is counted in tokens."""

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import islice

from ..interfaces import GenerationOptions

CAREFUL_WINDOW = 8192  # for a model about which nothing is known
INSTRUCTIONS = 1200  # no prompt of devtool adds more to what it is about

# Each model has its own tokens. This finds about as many as the most wasteful of three
# common vocabularies (Qwen 2.5, Gemma 4 and CodeGemma, measured on 2026-12-30), for code,
# prose, tables and lock files. The length alone says little: a token has about four
# characters in code, two in a lock file, and one in a table of numbers.
_PIECE = re.compile(
    r"[A-Z]?[a-z]{1,4}|[A-Z]{1,3}"  # a word or a part of it, such as "Name" in userName
    r"|\d"
    r"|\s{2,}"  # a single space belongs to the word behind it
    r"|[^\w\s]{1,2}|_"
    r"|[\u2e80-\U0003ffff]{1,2}"  # Chinese, Japanese and Korean
    r"|[^\W\d_]{1,3}"
)
_SAMPLE = 50_000  # characters: counting all of a very long text would take seconds
_MARK = "\n\n... [The rest is left out: it does not fit.]"


def estimate_tokens(text: str) -> int:
    """Return about how many tokens *text* takes."""
    parts = [text]
    if len(text) > 4 * _SAMPLE:
        starts = range(0, len(text), len(text) // 4)[:4]
        parts = [text[start : start + _SAMPLE] for start in starts]
    pieces = sum(1 for part in parts for _ in _PIECE.finditer(part))
    return math.ceil(pieces * len(text) / max(1, sum(map(len, parts))))


@dataclass(frozen=True)
class Budget:
    """What fits into a request.

    ``window`` is what the request and its answer may take together, and ``room`` what
    that leaves for the text, besides the instructions of devtool.
    """

    window: int
    room: int


def make_budget(
    options: GenerationOptions, find_limit: Callable[[], int | None], needed: int
) -> Budget:
    """Find out how much text a request may contain.

    Args:
        options: The settings of the request. Its ``context_window`` decides, if it has
            one.
        find_limit: Returns the window of the model itself, if it is known. That can take
            a request to the server, so it is only called for a text that may not fit.
        needed: The size of what is waiting to be sent.
    """
    window = options.context_window or CAREFUL_WINDOW
    budget = _divide(min(window, CAREFUL_WINDOW), options)
    if needed <= budget.room:
        return budget
    limit = find_limit()
    if options.context_window:
        window = min(window, limit or window)
    else:
        window = limit or CAREFUL_WINDOW
    return _divide(window, options)


def _divide(window: int, options: GenerationOptions) -> Budget:
    """Leave room for the instructions and for the answer."""
    answer = options.max_output_tokens or 0
    if answer <= 0:  # there is no limit
        answer = window // 4
    answer = min(answer, window // 2)
    return Budget(window, window - answer - min(INSTRUCTIONS, window // 8))


def fit_payload(texts: Sequence[str], tokens: int) -> list[str]:
    """Shorten texts so that together they have at most about *tokens*.

    The first one is what the request is about, and gets the most room. Each of the others
    can take a quarter at most, and what is left over.
    """
    sizes, share = [estimate_tokens(text) for text in texts], tokens // 4
    fitting: list[str] = []
    for number, text in enumerate(texts):
        reserved = sum(min(size, share) for size in sizes[number + 1 :])
        used = sum(map(estimate_tokens, fitting))
        fitting.append(shorten(text, tokens - used - reserved))
    return fitting


def shorten(text: str, tokens: int) -> str:
    """Return the start of *text*, with a mark that the rest is missing."""
    if len(text) <= tokens or _find_end(text, tokens) == len(text):
        return text
    return text[: _find_end(text, tokens - estimate_tokens(_MARK))] + _MARK


def _find_end(text: str, tokens: int) -> int:
    """Return how many characters of *text* take at most *tokens*."""
    rest = islice(_PIECE.finditer(text), max(0, tokens), None)
    beyond = next(rest, None)
    return beyond.start() if beyond else len(text)
