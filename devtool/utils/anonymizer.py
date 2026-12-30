"""Anonymization engine for sanitizing sensitive data before cloud export.

RFC 013: Code Anonymization & Sanitization Engine
"""

import re
import tomllib
from collections.abc import Iterable
from pathlib import Path
from typing import Dict

from ..errors import ConfigError
from .path_utils import short_path

_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
# The endings that no attribute, method or file has. "app.name" or "main.py" is code.
_ENDINGS = (
    "com|net|org|edu|gov|int|fr|de|eu|uk|ch|be|es|nl|ca|jp|cn|au|br|"
    "cloud|tech|online|site|website|store|agency|company|bank|"
    "local|internal|intranet|corp|lan"
)
_DOMAIN = re.compile(
    rf"\b(?i:https?://(?:{_LABEL}\.)+[a-z]{{2,}})\b"
    rf"|(?<![\w.$@>-])(?:{_LABEL}\.)+(?:{_ENDINGS})\b(?![\w(\[=-]|\.\w|\s*[(=])"
    rf"|(?<=[\"'])(?:{_LABEL}\.){{2,}}(?:io|ai|dev|app|co|me|info)(?=[\"':/])"
    # In capitals, as some systems write the names of machines: DB01.SHOP.INTERNAL
    # STATUS.ONLINE is code, so most endings need one more part in front.
    rf"|(?<![\w.$@>-])(?:{_LABEL.upper()}\.)+"
    rf"(?:COM|NET|ORG|(?<=\.){_LABEL.upper()}\.(?:{_ENDINGS.upper()}))"
    r"\b(?![\w(\[=-]|\.\w)",
)


class AnonymizationDictionary:
    """Manages consistent entity mapping for anonymization."""

    def __init__(self) -> None:
        """Initialize the mapping dictionary."""
        self.mapping: Dict[str, str] = {}
        self.counter: Dict[str, int] = {}

    def add_mapping(self, original: str, category: str) -> str:
        """Add or retrieve a consistent mapping for an entity.

        Args:
            original: The original sensitive entity.
            category: The category (e.g., 'COMPANY', 'DOMAIN', 'EMAIL').

        Returns:
            The replacement placeholder.
        """
        if original in self.mapping:
            return self.mapping[original]

        if category not in self.counter:
            self.counter[category] = 1

        replacement = f"[{category}_{self.counter[category]}]"
        self.mapping[original] = replacement
        self.counter[category] += 1
        return replacement


class Anonymizer:
    """Anonymizes code by replacing PII, secrets, and proprietary terms."""

    def __init__(
        self, config_path: Path | None = None, ignored: Iterable[str] | None = None
    ) -> None:
        """Initialize the anonymizer.

        Args:
            config_path: Optional path to .devtool-dictionary.toml file.
            ignored: What to leave as it is. By default, what the file
                ``.devtool-ignore-secrets`` of the current folder lists.
        """
        self.dictionary = AnonymizationDictionary()
        self.blocklist = self._load_blocklist(config_path)
        self.ignore_list = self._load_ignore_list() if ignored is None else [*ignored]

    def _load_blocklist(self, config_path: Path | None) -> list[str]:
        """Load the blocklist from config file.

        Args:
            config_path: Path to .devtool-dictionary.toml.

        Returns:
            List of terms to redact, the longest first: one can be a part of another.

        Raises:
            ConfigError: If it is not valid. Without it, names would be sent as they are.
        """
        if config_path is None:
            config_path = Path.home() / ".devtool-dictionary.toml"

        if not config_path.exists():
            return []

        label = short_path(config_path)
        hint = 'It has to say which names to replace: redact_terms = ["Acme", "Zeus"]'
        try:
            data = tomllib.loads(config_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as error:  # also if it is not in UTF-8
            raise ConfigError(f"{label} cannot be read: {error}.", hint=hint) from error
        terms = data.get("redact_terms", [] if not data else None)
        if not isinstance(terms, list) or not all(isinstance(t, str) for t in terms):
            raise ConfigError(f"{label} has no list of names.", hint=hint)
        return sorted(filter(None, map(str.strip, terms)), key=len, reverse=True)

    def _load_ignore_list(self) -> list[str]:
        """Load patterns to ignore from .devtool-ignore-secrets.

        Returns:
            List of patterns to skip during anonymization.
        """
        ignore_file = Path.cwd() / ".devtool-ignore-secrets"
        if not ignore_file.exists():
            return []

        return [
            line.strip()
            for line in ignore_file.read_text().splitlines()
            if line.strip()
        ]

    def anonymize(self, content: str) -> str:
        """Anonymize code content.

        Args:
            content: The code to anonymize.

        Returns:
            The anonymized code.
        """
        result = content

        # 1. Redact blocklisted terms
        for term in self.blocklist:
            if self._should_ignore(term):
                continue
            replacement = self.dictionary.add_mapping(term, "COMPANY_NAME")
            # Not inside of a word. A term can also start or end with a sign: "Acme Inc."
            result = re.sub(rf"(?<!\w){re.escape(term)}(?!\w)", replacement, result)

        # 2. Redact email addresses
        email_pattern = (
            r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]++@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
        )
        result = self._replace_matches(result, email_pattern, "EMAIL", self.dictionary)

        # 3. Redact domain names (heuristically)
        result = self._replace_matches(result, _DOMAIN, "DOMAIN", self.dictionary)

        # 4. Redact high-entropy strings (likely secrets/keys)
        result = self._redact_high_entropy(result)

        return result

    def _should_ignore(self, pattern: str) -> bool:
        """Check if pattern is in ignore list.

        Args:
            pattern: Pattern to check.

        Returns:
            True if should be ignored.
        """
        return any(pattern in ignore for ignore in self.ignore_list)

    def _replace_matches(
        self,
        content: str,
        pattern: str | re.Pattern[str],
        category: str,
        dictionary: AnonymizationDictionary,
    ) -> str:
        """Replace regex matches with anonymized placeholders.

        Args:
            content: The content to process.
            pattern: The regex pattern.
            category: The category name.
            dictionary: The anonymization dictionary.

        Returns:
            Content with matches replaced.
        """

        def replacer(match):  # type: ignore
            original = match.group(0)
            if self._should_ignore(original):
                return original
            return dictionary.add_mapping(original, category)

        return re.sub(pattern, replacer, content)

    def _redact_high_entropy(self, content: str) -> str:
        """Redact high-entropy strings that likely contain secrets.

        Args:
            content: The content to process.

        Returns:
            Content with high-entropy strings redacted.
        """
        # Pattern for AWS keys (AKIA...)
        content = re.sub(r"AKIA[0-9A-Z]{16}", "[AWS_ACCESS_KEY]", content)

        # Pattern for JWT-like tokens (base64 segments separated by dots)
        jwt_pattern = r"eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.?[A-Za-z0-9_-]*"
        content = re.sub(jwt_pattern, "[JWT_TOKEN]", content)

        # Pattern for Stripe API keys
        content = re.sub(r"sk_(?:live|test)_[A-Za-z0-9]{20,}", "[STRIPE_KEY]", content)

        # Pattern for SSH private keys
        content = re.sub(
            r"-----BEGIN (?:RSA|EC|OPENSSH) PRIVATE KEY-----",
            "[SSH_PRIVATE_KEY_START]",
            content,
        )
        content = re.sub(
            r"-----END (?:RSA|EC|OPENSSH) PRIVATE KEY-----",
            "[SSH_PRIVATE_KEY_END]",
            content,
        )

        return content

    @staticmethod
    def _calculate_entropy(value: str) -> float:
        """Calculate Shannon entropy of a string.

        Args:
            value: The string to analyze.

        Returns:
            Entropy value (bits per character).
        """
        import math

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
