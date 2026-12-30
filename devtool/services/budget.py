"""How much text a model can read at once (RFC 028 §7). Everything is counted in tokens."""

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import Literal

from ..interfaces import GenerationOptions
from ..utils.secrets_scanner import SecretsScanner

Source = Literal["setting", "model", "assumption"]

CAREFUL_WINDOW = 8192  # for a model about which nothing is known
_SMALL_WINDOW = 4096  # what one's own server may be set up for, to save memory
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
    that leaves for the text, besides the instructions of devtool. ``source`` tells what
    decides about the window: the settings, what the model can read, or an assumption,
    because nobody knows that.
    """

    window: int
    room: int
    source: Source


def make_budget(
    options: GenerationOptions,
    find_limit: Callable[[], int | None],
    needed: int,
    least: int | None = None,
    own_server: bool = False,
) -> Budget:
    """Find out how much text a request may contain.

    Args:
        options: The settings of the request. Its ``context_window`` decides, if it has
            one.
        find_limit: Returns the window of the model itself, if it is known. That can take
            a request to the server, so it is only called for a text that may not fit.
        needed: The size of what is waiting to be sent.
        least: What the model can read in any case, if its window is not known.
        own_server: Whether it runs on a machine of the user, or of the same network.
    """
    setting = options.context_window
    usual = _SMALL_WINDOW if own_server and not setting else CAREFUL_WINDOW
    budget = _divide(min(setting or usual, usual), options, "assumption")
    if needed <= budget.room:
        return budget
    limit = find_limit()
    if setting and (limit is None or setting < limit):
        return _divide(setting, options, "setting")
    if limit:
        return _divide(limit, options, "model")
    return _divide(least or CAREFUL_WINDOW, options, "assumption")


def _divide(window: int, options: GenerationOptions, source: Source) -> Budget:
    """Leave room for the instructions and for the answer."""
    answer = options.max_output_tokens or 0
    if answer <= 0:  # there is no limit
        answer = window // 4
    answer = min(answer, window // 2)
    return Budget(window, window - answer - min(INSTRUCTIONS, window // 8), source)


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
    return cut(text, _find_end(text, tokens - estimate_tokens(_MARK))) + _MARK


def cut(text: str, length: int) -> str:
    """Return the start of *text*, with at most *length* characters.

    It never ends inside of a secret: half of a key does not look like one anymore, so
    nothing would stop it later.
    """
    if len(text) <= length:
        return text
    secret = SecretsScanner([]).find_split(text, length)
    return text[: length if secret is None else secret]


def _find_end(text: str, tokens: int) -> int:
    """Return how many characters of *text* take at most *tokens*."""
    rest = islice(_PIECE.finditer(text), max(0, tokens), None)
    beyond = next(rest, None)
    return beyond.start() if beyond else len(text)
