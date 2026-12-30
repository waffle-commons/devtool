"""High-entropy secrets scanner for detecting exposed credentials.

RFC 014: High-Entropy Secrets Scanner (Pre-LLM)
"""

import math
import re
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NamedTuple

IGNORE_FILE = ".devtool-ignore-secrets"

_PRIVATE_KEY = "private_key"
_KEY_BEGINS = r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"
_KEY_ENDS = re.compile(r"-----END (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----")
_LONGEST_KEY = 20_000  # characters
# The lines of a key whose first or last line is missing: a diff or a part of a file can
# start and stop anywhere.
_AFTER_BEGIN = re.compile(r"""[-+\w/=:,.\\"' ]*\s*""")
_BEFORE_END = re.compile(r"[^\w\n]*[\w+/]{16,}[^\w\n]*(?:n[^\w\n]*)?\n")
_LONG_WORD = re.compile(r"""["']([A-Za-z0-9+/=_-]{32,})["']""")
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
    """
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return [line.strip() for line in lines if line.strip()]


class SecretsScanner:
    """Scans code for high-entropy secrets and known credential patterns."""

    # Known patterns for common secrets
    PATTERNS = {
        "aws_key": r"AKIA[0-9A-Z]{16}",
        "aws_secret": r"aws_secret_access_key[ \t]*=[ \t]*['\"]?[A-Za-z0-9/+=]{40}['\"]?",
        "stripe_key": r"sk_(?:live|test)_[A-Za-z0-9]{20,}",
        "github_token": r"gh[pousr]_[A-Za-z0-9_]{36,255}|github_pat_[A-Za-z0-9_]{50,}",
        "gitlab_token": r"glpat-[A-Za-z0-9_-]{20,}",
        "jwt_token": r"eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.?[A-Za-z0-9_-]*",
        _PRIVATE_KEY: _KEY_BEGINS,
        "anthropic_key": r"sk-ant-[A-Za-z0-9_-]{20,}",
        # Names in style sheets start with "sk-" too, but have no capitals and digits.
        "openai_key": r"(?-i:\bsk-(?=[\w-]*[0-9])(?=[\w-]*[A-Z])[A-Za-z0-9_-]{20,})",
        "openrouter_key": r"sk-or-v1-[0-9a-f]{32,}",
        "google_key": r"(?-i:AIza[A-Za-z0-9_-]{35})",
        "huggingface_token": r"(?-i:\bhf_[A-Za-z0-9]{30,})",
        "groq_key": r"\bgsk_[A-Za-z0-9]{40,}",
        "xai_key": r"\bxai-[A-Za-z0-9]{40,}",
        "api_key": r"api[_-]?key[ \t]*[=:][ \t]*['\"]?[A-Za-z0-9]{32,}['\"]?",
        "slack_token": r"xox[abeoprs]-(?:[0-9]+-){1,3}[A-Za-z0-9-]{20,}",
        "docker_config": r"\"auth\":\s*\"[A-Za-z0-9+/=]{20,}\"",
        # Without quotes, it can also be code, such as a function that is called.
        "password": r"password[ \t]*[=:][ \t]*(?:['\"][A-Za-z0-9!@#$%^&*]{12,}['\"]?"
        r"|[A-Za-z0-9!@#$%^&*]{12,}(?![\w!@#$%^&*(.\[]))",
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
        parts: list[str] = []
        position = 0
        for span in spans:
            lines = content.count("\n", span.start, span.end)
            parts += [content[position : span.start], f"[{span.pattern_name}]"]
            parts.append("\n" * lines)
            position = span.end
        parts.append(content[position:])
        return "".join(parts), [self._describe(content, span) for span in spans]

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
                    yield name, match.start(), end
        for match in _KEY_ENDS.finditer(content):
            if match.end() not in whole_keys and not self._is_ignored(match.group()):
                start = self._find_start_of_key(content, match.start())
                yield _PRIVATE_KEY, start, match.end()
        # Look for quoted or assigned values
        for match in _LONG_WORD.finditer(content):
            value = match.group(1)
            # Threshold: 4.5 bits per character suggests randomness
            is_random = self._calculate_entropy(value) > 4.5
            if is_random and not _HARMLESS.match(value) and not self._is_ignored(value):
                yield "high_entropy", match.start(1), match.end(1)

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
        start = line = content.rfind("\n", 0, position) + 1
        while line:
            line = content.rfind("\n", 0, line - 1) + 1
            if not _BEFORE_END.fullmatch(content, line, start):
                break
            start = line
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
