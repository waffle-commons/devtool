"""High-entropy secrets scanner for detecting exposed credentials.

RFC 014: High-Entropy Secrets Scanner (Pre-LLM)
"""

import math
import re
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import NamedTuple

from ..errors import ConfigError
from .path_utils import short_path

IGNORE_FILE = ".devtool-ignore-secrets"

_PRIVATE_KEY = "private_key"
_KEY_BEGINS = r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"
_KEY_ENDS = re.compile(r"-----END (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----")
_LONGEST_KEY = 20_000  # characters
# The lines of a key whose first or last line is missing: a diff or a part of a file can
# start and stop anywhere.
_AFTER_BEGIN = re.compile(r"""[-+\w/=:,.\\"' ]*\s*""")
_BEFORE_END = re.compile(r"[^\w\n]*[\w+/]{16,}[^\w\n]*(?:n[^\w\n]*)?\n")
_LAST_LINES = re.compile(r"[^\w\n]*[\w+/]{1,15}[^\w\n]*(?:n[^\w\n]*)?\n")  # one or two
# What shows that a key follows its first line, or is in front of its last one. Code that
# only looks for keys, or a template for one, has nothing like that.
_KEY_MATERIAL = re.compile(r"[A-Za-z0-9+/]{16,}")
_HEADERS = 400  # characters that can be in between, such as the version of PGP

# How a name and its value are written: name = "x", "name": "x", 'name' => 'x', name := "x",
# name 'x' in SQL, <name>x</name>, and all that inside of another text, with \" for ".
_QUOTE = r"\\?['\"]"
_IS = rf"(?:{_QUOTE})?(?:[ \t]*(?:=>|:=|[=:])[ \t]*|[ \t]+(?={_QUOTE})|>[ \t]*)"
_REST_IN_QUOTES = r"(?:(?!(?P=q))(?:\\.|[^\n]))*(?:(?P=q))?"
_REST = r"[^\s'\"<>]{0,200}"
# A value with a digit or a sign in it: no word, and not the name of a field or a variable.
_MIXED = (
    r"(?![$]|\.{0,2}/\w+/)"  # a variable, or a path
    r"(?=[0-9]|[^\s'\"][^\s'\"]{0,200}?[0-9!@#%^&*])[\w!@#$%^&*.+/=-]{12,}"
)
# Without quotes, a value can also be code: a call, an index, or an attribute.
_NO_CODE = r"(?![\w!@#$%^&*(.\[/+=-])"
_NAME = r"[a-z_-]++(?:[0-9]{1,3}+[a-z_-]*+)?+"
_ATTRIBUTE = rf"(?:{_NAME}\.)+{_NAME}{_NO_CODE}"
_PASSWORD = r"(?:pass(?:word|wd|phrase)|(?-i:_PASS|_PWD))"

_LONG_WORD = re.compile(
    r"""["']([A-Za-z0-9+/=_-]{32,})["']"""
    rf"|(?:secret|token|key){_IS}([A-Za-z0-9+/=_-]{{32,}}){_NO_CODE}",
    re.IGNORECASE,
)
# As random as a key, but public: the checksum of a package, and the alphabet.
_HARMLESS = re.compile(r"sha(?:256|384|512)-|.*abcdefghijklmnopqrstuvwxyz", re.I)


class SecretMatch(NamedTuple):
    """Represents a detected secret match."""

    pattern_name: str
    value: str
    line_number: int
    column: int


class _Span(NamedTuple):
    """Where a secret is in a text."""

    pattern_name: str
    start: int
    end: int
    line_number: int
    column: int


def read_patterns(path: Path) -> list[str]:
    """Return the patterns for values that look like secrets but are none.

    Args:
        path: A file with one regular expression per line. It may not exist.

    Raises:
        ConfigError: If a line is no regular expression.
    """
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    patterns = []
    for number, line in enumerate(map(str.strip, lines), 1):
        if not line:
            continue
        try:
            re.compile(line)
        except re.error as error:
            raise ConfigError(
                f"{short_path(path)}, line {number}: {line} is no regular expression: "
                f"{error}.",
                hint="Put a \\ in front of signs that mean themselves, such as . * + ? [ (",
            ) from error
        patterns.append(line)
    return patterns


class SecretsScanner:
    """Scans code for high-entropy secrets and known credential patterns."""

    # Known patterns for common secrets
    PATTERNS = {
        "aws_key": r"AKIA[0-9A-Z]{16}",
        "aws_secret": rf"(?:aws_)?secret_?access_?key{_IS}(?:{_QUOTE})?"
        rf"[A-Za-z0-9/+=]{{40}}(?![A-Za-z0-9/+=])(?:{_QUOTE})?",
        "stripe_key": r"sk_(?:live|test)_[A-Za-z0-9]{20,}",
        "github_token": r"gh[pousr]_[A-Za-z0-9_]{36,255}|github_pat_[A-Za-z0-9_]{50,}",
        "gitlab_token": r"glpat-[A-Za-z0-9_-]{20,}",
        "jwt_token": r"eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.?[A-Za-z0-9_-]*",
        _PRIVATE_KEY: _KEY_BEGINS,
        # The same in base64, as in a secret of Kubernetes, but no public key or certificate.
        "encoded_key": r"(?-i:LS0tLS1CRUdJTi(?!BD|BQVUJM)[A-Za-z0-9+/=]{40,})"
        r"(?:\n[-+ \t\"']*[A-Za-z0-9+/=]{20,}[\"',\\]*)*",
        "anthropic_key": r"sk-ant-[A-Za-z0-9_-]{20,}",
        # Names in style sheets start with "sk-" too, but have no capitals and digits.
        "openai_key": r"(?-i:\bsk-(?=[\w-]*[0-9])(?=[\w-]*[A-Z])[A-Za-z0-9_-]{20,})",
        "openrouter_key": r"sk-or-v1-[0-9a-f]{32,}",
        "google_key": r"(?-i:AIza[A-Za-z0-9_-]{35})",
        "huggingface_token": r"(?-i:\bhf_[A-Za-z0-9]{30,})",
        "groq_key": r"\bgsk_[A-Za-z0-9]{40,}",
        "xai_key": r"\bxai-[A-Za-z0-9]{40,}",
        "api_key": rf"api[_-]?key{_IS}(?:(?P<q>{_QUOTE})(?=[\w-]*[0-9])[\w-]{{32,}}"
        rf"{_REST_IN_QUOTES}|(?=\w*[0-9])[A-Za-z0-9]{{32,}}{_REST})",
        "slack_token": r"xox[abeoprs]-(?:[0-9]+-){1,3}[A-Za-z0-9-]{20,}",
        "docker_config": r"\"auth\":\s*\"[A-Za-z0-9+/=]{20,}\"",
        "password": rf"{_PASSWORD}{_IS}(?:(?P<q>{_QUOTE})"
        rf"(?:[A-Za-z0-9!@#$%^&*]{{12,}}(?=(?P=q)|\s|$)|{_MIXED}){_REST_IN_QUOTES}"
        rf"|(?!{_ATTRIBUTE}){_MIXED}{_NO_CODE}{_REST})",
        # In a call, as in put("password", "x"). A longer list only has names of fields.
        "password_argument": rf"\([ \t]*{_QUOTE}[\w.-]*{_PASSWORD}{_QUOTE}[ \t]*,[ \t]*"
        rf"(?P<q>{_QUOTE}){_MIXED}{_REST_IN_QUOTES}(?=[ \t]*\))",
        "password_in_url": rf"(?<=://)[^\s/:@'\"]*:(?=[^\s/@'\"]*@){_MIXED}(?=@)",
    }

    def __init__(self, ignored: Iterable[str] | None = None) -> None:
        """Initialize the secrets scanner.

        Args:
            ignored: Patterns for values that are no secrets. By default, those that the
                file ``.devtool-ignore-secrets`` of the current folder lists.
        """
        if ignored is None:
            ignored = read_patterns(Path.cwd() / IGNORE_FILE)
        self.ignore_patterns = list(ignored)

    def scan(self, content: str) -> list[SecretMatch]:
        """Scan content for secrets.

        Args:
            content: The code/text to scan.

        Returns:
            List of detected secrets.
        """
        return [self._describe(content, span) for span in self._find(content)]

    def redact(self, content: str) -> tuple[str, list[SecretMatch]]:
        """Replace each secret by a placeholder. The lines keep their numbers.

        Args:
            content: The code/text to clean.

        Returns:
            The text without the secrets, and what was found.
        """
        spans = list(self._find(content))
        places = [(span.start, span.end, span.pattern_name) for span in spans]
        return _blank(content, places), [self._describe(content, s) for s in spans]

    def redact_parts(
        self, whole: str, parts: Sequence[str]
    ) -> list[tuple[str, list[SecretMatch]]]:
        """Replace the secrets in parts of a text, such as those of an index.

        A part can start or end inside of a secret, and then has a piece that does not look
        like one anymore. So the secrets are looked for in the whole text.

        Args:
            whole: The text.
            parts: What was cut out of it, as it is.

        Returns:
            For each part, its text without the secrets, and what was found. The lines are
            those of the whole text.
        """
        spans = list(self._find(whole))
        return [
            self._redact_part(whole, part, spans) if part else ("", [])
            for part in parts
        ]

    def _redact_part(
        self, whole: str, part: str, spans: Sequence[_Span]
    ) -> tuple[str, list[SecretMatch]]:
        places: list[tuple[int, int, str]] = []
        found: list[SecretMatch] = []
        for span in spans:
            last = span.end - 1 + len(part)
            start = whole.find(part, max(0, span.start - len(part) + 1), last)
            if start >= 0:
                found.append(self._describe(whole, span))
            while start >= 0:  # the same text can be there more than once
                low, high = max(0, span.start - start), min(len(part), span.end - start)
                places.append((low, high, span.pattern_name))
                start = whole.find(part, start + 1, last)
        return _blank(part, sorted(places)), found

    def find_split(self, content: str, position: int) -> int | None:
        """Return where the secret starts that a cut at *position* would split, if any."""
        for span in self._find(content):
            if span.start < position < span.end:
                return span.start
        return None

    @staticmethod
    def _describe(content: str, span: _Span) -> SecretMatch:
        value = content[span.start : span.end].splitlines()[0]
        return SecretMatch(
            pattern_name=span.pattern_name,
            value=value[:50],  # Truncate for display
            line_number=span.line_number,
            column=span.column,
        )

    def _find(self, content: str) -> Iterator[_Span]:
        """Yield each secret once, even if several patterns match it, in their order."""
        found: list[tuple[str, int, int]] = []
        matches = sorted(self._match(content), key=lambda match: (match[1], -match[2]))
        for name, start, end in matches:
            if found and start < found[-1][2]:
                name, start, before = found.pop()
                end = max(end, before)
            found.append((name, start, end))
        lines = [0, *(m.end() for m in re.finditer("\n", content))] if found else []
        for name, start, end in found:
            number = bisect_right(lines, start)
            yield _Span(name, start, end, number, start - lines[number - 1])

    def _match(self, content: str) -> Iterator[tuple[str, int, int]]:
        whole_keys = set()
        for name, pattern in self.PATTERNS.items():
            for match in re.finditer(pattern, content, re.IGNORECASE):
                if not self._is_ignored(match.group()):
                    end = match.end()
                    if name == _PRIVATE_KEY:
                        end = self._find_end_of_key(content, end)
                        whole_keys.add(end)
                        near = min(end, match.end() + _HEADERS)
                        if not _KEY_MATERIAL.search(content, match.end(), near):
                            continue
                    yield name, match.start(), end
        for match in _KEY_ENDS.finditer(content):
            if match.end() not in whole_keys and not self._is_ignored(match.group()):
                start = self._find_start_of_key(content, match.start())
                if _KEY_MATERIAL.search(content, start, match.start()):
                    yield _PRIVATE_KEY, start, match.end()
        # Look for quoted or assigned values
        for match in _LONG_WORD.finditer(content):
            value = match.group(1) or match.group(2)
            # Threshold: 4.5 bits per character suggests randomness
            is_random = self._calculate_entropy(value) > 4.5
            if is_random and not _HARMLESS.match(value) and not self._is_ignored(value):
                yield "high_entropy", *match.span(match.lastindex or 0)

    @staticmethod
    def _find_end_of_key(content: str, position: int) -> int:
        """Return where the key ends whose first line ends at *position*."""
        limit = position + _LONGEST_KEY
        end = _KEY_ENDS.search(content, position, limit)
        another = re.compile(_KEY_BEGINS).search(content, position, limit)
        if end and not (another and another.start() < end.start()):
            return end.end()
        for line in content[position:limit].splitlines(keepends=True):
            if not _AFTER_BEGIN.fullmatch(line):
                break
            position += len(line)
        return position

    @staticmethod
    def _find_start_of_key(content: str, position: int) -> int:
        """Return where the key starts whose last line starts at *position*."""
        start = below = content.rfind("\n", 0, position) + 1
        short = 0
        while below:
            line = content.rfind("\n", 0, below - 1) + 1
            if _BEFORE_END.fullmatch(content, line, below):
                start = line
            elif short == 2 or not _LAST_LINES.fullmatch(content, line, below):
                break
            short += start != line
            below = line
        return start

    def _is_ignored(self, value: str) -> bool:
        """Check if value matches any ignore pattern.

        Args:
            value: The value to check.

        Returns:
            True if should be ignored.
        """
        return any(re.search(pattern, value) for pattern in self.ignore_patterns)

    @staticmethod
    def _calculate_entropy(value: str) -> float:
        """Calculate Shannon entropy of a string.

        Args:
            value: The string to analyze.

        Returns:
            Entropy value (bits per character).
        """
        if not value:
            return 0.0

        # Count character frequencies
        frequencies: dict[str, int] = {}
        for char in value:
            frequencies[char] = frequencies.get(char, 0) + 1

        # Calculate entropy
        entropy = 0.0
        for count in frequencies.values():
            probability = count / len(value)
            entropy -= probability * math.log2(probability)

        return entropy


def _blank(text: str, places: Iterable[tuple[int, int, str]]) -> str:
    """Put names in the place of secrets. The lines keep their numbers.

    Args:
        text: What contains them.
        places: Where each one starts and ends, and its name, in their order.
    """
    parts: list[str] = []
    position = 0
    for start, end, name in places:
        if end <= position:
            continue
        lines = text.count("\n", max(start, position), end)
        if start >= position:
            parts += [text[position:start], f"[{name}]"]
        parts.append("\n" * lines)
        position = end
    return "".join([*parts, text[position:]])
