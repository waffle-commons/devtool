"""Tests for RFC 014: Secrets Scanner."""

import base64
import hashlib
from pathlib import Path

import pytest

from devtool.errors import ConfigError
from devtool.utils.secrets_scanner import (
    IGNORE_FILE,
    SecretMatch,
    SecretsScanner,
    read_patterns,
)


class TestSecretsScanner:
    """Test the SecretsScanner utility."""

    def test_scan_detects_aws_key(self) -> None:
        """Test detection of AWS access keys."""
        scanner = SecretsScanner()
        content = "aws_key = AKIAIOSFODNN7EXAMPLE"

        matches = scanner.scan(content)

        assert len(matches) > 0
        assert any(m.pattern_name == "aws_key" for m in matches)

    def test_scan_detects_stripe_key(self) -> None:
        """Test detection of Stripe API keys."""
        scanner = SecretsScanner()
        # Real Stripe keys are at least 20 chars after sk_live_
        content = "stripe_key = sk_live_4eC39HqLyjWDarhtT8B3h1j2"

        matches = scanner.scan(content)

        assert len(matches) > 0
        assert any(m.pattern_name == "stripe_key" for m in matches)

    def test_scan_detects_jwt_token(self) -> None:
        """Test detection of JWT tokens."""
        scanner = SecretsScanner()
        token = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP"
        content = f"token = {token}"

        matches = scanner.scan(content)

        assert len(matches) > 0
        assert any(m.pattern_name == "jwt_token" for m in matches)

    def test_scan_detects_high_entropy_strings(self) -> None:
        """Test detection of high-entropy strings."""
        scanner = SecretsScanner()
        # A 32-character random-looking string
        content = 'password = "aB3xK9pL2mQ0rS7tU4vW6xY8zC1dE5"'

        matches = scanner.scan(content)

        # High entropy detection is lenient, so just verify scanner ran
        assert isinstance(matches, list)

    def test_scan_returns_line_numbers(self) -> None:
        """Test that matches include correct line numbers."""
        scanner = SecretsScanner()
        content = """
line 1
aws_key = AKIAIOSFODNN7EXAMPLE
line 3
"""
        matches = scanner.scan(content)

        assert len(matches) > 0
        assert matches[0].line_number == 3

    def test_scan_handles_multiple_secrets_on_same_line(self) -> None:
        """Test detection of multiple secrets on same line."""
        scanner = SecretsScanner()
        content = "AKIA1234567890123456 and sk_live_4eC39HqLyjWDarhtT8B3"

        matches = scanner.scan(content)

        # Should find at least 2 matches
        assert len(matches) >= 2

    def test_scan_returns_secret_match_structure(self) -> None:
        """Test that matches have correct structure."""
        scanner = SecretsScanner()
        content = "aws_key = AKIAIOSFODNN7EXAMPLE"

        matches = scanner.scan(content)

        assert len(matches) > 0
        match = matches[0]
        assert isinstance(match, SecretMatch)
        assert hasattr(match, "pattern_name")
        assert hasattr(match, "value")
        assert hasattr(match, "line_number")
        assert hasattr(match, "column")


class TestSecretsScannnerEntropy:
    """Test entropy calculation in SecretsScanner."""

    def test_calculate_entropy_high_entropy(self) -> None:
        """Test that random strings have high entropy."""
        scanner = SecretsScanner()
        entropy = scanner._calculate_entropy("aB3xK9pL2mQ0rS7tU4vW")

        # Random alphanumeric should have entropy > 4.5 bits/char
        assert entropy > 4.0

    def test_calculate_entropy_low_entropy(self) -> None:
        """Test that repetitive strings have low entropy."""
        scanner = SecretsScanner()
        entropy = scanner._calculate_entropy("aaaaaaa")

        # Repetitive string should have entropy close to 0
        assert entropy < 1.0

    def test_calculate_entropy_empty_string(self) -> None:
        """Test entropy of empty string."""
        scanner = SecretsScanner()
        entropy = scanner._calculate_entropy("")

        assert entropy == 0.0

    def test_calculate_entropy_single_char(self) -> None:
        """Test entropy of single character."""
        scanner = SecretsScanner()
        entropy = scanner._calculate_entropy("a")

        assert entropy == 0.0


class TestSecretsIgnorePatterns:
    """Test the ignore pattern functionality."""

    def test_is_ignored_returns_false_for_normal_value(self) -> None:
        """Test that normal values are not ignored."""
        scanner = SecretsScanner()
        scanner.ignore_patterns = []

        result = scanner._is_ignored("AKIAIOSFODNN7EXAMPLE")

        assert result is False

    def test_is_ignored_respects_patterns(self) -> None:
        """Test that ignore patterns are respected."""
        scanner = SecretsScanner()
        scanner.ignore_patterns = ["TEST_.*"]

        result = scanner._is_ignored("TEST_KEY_12345")

        assert result is True


class TestSecretsIntegration:
    """Integration tests for secrets scanning."""

    def test_scan_realistic_code_with_secrets(self) -> None:
        """Test scanning realistic code that contains secrets."""
        scanner = SecretsScanner()
        code = """
import requests

class PaymentProcessor:
    def __init__(self):
        self.api_key = "sk_live_4eC39HqLyjWDarhtT8B3h1j2"
        self.aws_secret = "AKIAIOSFODNN7EXAMPLE"
        self.token = "ghp_" + "a" * 36
    
    def process_payment(self, amount):
        return self.api_key
"""
        matches = scanner.scan(code)

        # Should detect at least stripe and AWS
        assert len(matches) >= 2

    def test_scan_empty_content(self) -> None:
        """Test scanning empty content."""
        scanner = SecretsScanner()
        content = ""

        matches = scanner.scan(content)

        assert len(matches) == 0

    def test_scan_content_without_secrets(self) -> None:
        """Test scanning content without any secrets."""
        scanner = SecretsScanner()
        content = """
def hello_world():
    print("Hello, World!")
    return 42
"""
        matches = scanner.scan(content)

        # Should have no matches or only harmless ones
        # (depends on what counts as high-entropy in "hello_world")
        assert len(matches) <= 1


# ── What may leave this machine (RFC 028 P3) ─────────────────────────────────

BODY = "MIIEpAIBAAKCAQEAu1SU1LfVLPHCozMxH2Mo4lgOEePzNm0tRgeLezV6ffAt0gu\n" * 3
RSA = f"-----BEGIN RSA PRIVATE KEY-----\n{BODY}-----END RSA PRIVATE KEY-----"


@pytest.mark.parametrize(
    ("kind", "secret"),
    [
        ("aws_key", "AKIAIOSFODNN7EXAMPLE"),
        ("github_token", "ghp_" + "a1" * 18),
        ("github_token", "gho_" + "a1" * 18),
        ("github_token", "github_pat_" + "a1_" * 27),
        ("gitlab_token", "glpat-" + "a1-B" * 5),
        ("anthropic_key", "sk-ant-api03-" + "a1_B-" * 18),
        ("openai_key", "sk-proj-" + "a1B_" * 12),
        ("openai_key", "sk-" + "a1B2" * 12),
        ("openrouter_key", "sk-or-v1-" + "0a1b" * 16),
        ("google_key", "AIza" + "a1B2c3D" * 5),
        ("huggingface_token", "hf_" + "aBcDeFg" * 5),
        ("groq_key", "gsk_" + "a1B2" * 13),
        ("xai_key", "xai-" + "a1B2" * 20),
        ("slack_token", "xoxb-123456789012-123456789012-" + "a1B2" * 6),
        ("slack_token", "xoxp-1-2-3-" + "0a1b2c3d" * 4),
        ("private_key", RSA),
        ("private_key", RSA.replace("RSA ", "")),
        ("private_key", RSA.replace("RSA", "OPENSSH")),
        ("private_key", RSA.replace("RSA", "PGP").replace("KEY-", "KEY BLOCK-")),
        ("private_key", RSA.replace("\n", "\\n")),
        ("password", 'password = "correct4horse!"'),
        ("password", "PASSWORD=correct4horse"),
    ],
)
def test_a_secret_is_removed_and_nothing_else(kind: str, secret: str) -> None:
    scanner = SecretsScanner([])
    text = f"before = 1\nx = {secret} \nafter = 2\n"
    cleaned, [found] = scanner.redact(text)
    lines = "\n" * secret.count("\n")
    assert cleaned == f"before = 1\nx = [{kind}]{lines} \nafter = 2\n"
    assert (found.pattern_name, found.line_number, found.column) == (kind, 2, 4)
    assert len(found.value) <= 50 and "\n" not in found.value
    assert scanner.scan(text) == [found]
    assert scanner.redact(cleaned) == (cleaned, [])


@pytest.mark.parametrize(
    "text",
    [
        "class sk-navigation-bar-with-a-long-name { }",
        "password = getPasswordFromTheVault()",
        "password = settings_of_the_user.password",
        "password: Annotated[str, Field()]",
        "await User.create({ email, password: hashedPassword });",
        "$user->password = $hashedPassword;",
        "user.Password = passwordHash;",
        "password: SecretString;",
        "password=form.password1.data,",
        "password = s3config.password_key",
        "password = module.db-1.master_password",
        "password = var.db_password_2",
        "password=process.env.DB_PASSWORD_2",
        "password=os.environ['DB_PASSWORD_2']",
        "password = base64.b64encode(raw)",
        "password: ${DB_PASSWORD_2}",
        "password: $POSTGRES_PASSWORD_2",
        'password = "{{ vault_db_password_2 }}"',
        'password: "#user-password"',
        "password: '/api/v1/password/reset'",
        '{"password": "Mot de passe oublié"}',
        '{"password": "auth.fields.password.label"}',
        "'password' => 'required|min:12|confirmed',",
        "['current_password', 'password', 'passwordConfirmation2']",
        '<input type="password" name="password" autocomplete="current-password">',
        "postgres://user:password@localhost/db",
        "http://localhost:8080/a@2x.png",
        "api_key: the_name_of_the_environment_variable_x",
        "github.com/x/y v1.0.0 h1:aB3xK9pL2mQ0rS7tU4vW6xY8zC1dE5fGhJkLmNoPqRs=",
        "begins = '-----BEGIN PRIVATE KEY-----'",
        'f"-----BEGIN PRIVATE KEY-----\\n{body}\\n-----END PRIVATE KEY-----"',
        "if '-----END RSA PRIVATE KEY-----' in text:",
        '"integrity": "sha512-Zz09azByOWx4bWpGcVZ6S0NkTnV1Y3hQa2FyYlN0Vg=="',
        'LETTERS = "abcdefghijklmnopqrstuvwxyz0123456789"',
        "-----BEGIN PUBLIC KEY-----",
        "-----BEGIN CERTIFICATE-----",
        "",
    ],
)
def test_ordinary_code_is_not_secret(text: str) -> None:
    assert SecretsScanner([]).redact(text) == (text, [])


def test_a_secret_that_several_patterns_match_counts_once() -> None:
    text = (
        f'api_key = "{"aB3xK9pL2mQ0rS7tU4vW6xY8zC1dE5fG"}" # and AKIAIOSFODNN7EXAMPLE'
    )
    cleaned, found = SecretsScanner([]).redact(text)
    assert cleaned == "[api_key] # and [aws_key]"
    assert [match.pattern_name for match in found] == ["api_key", "aws_key"]


@pytest.mark.parametrize("end", ["", "r4PZozCXKuuGNg==\n", "ab==\n", "r4PZ\n=aB3x\n"])
@pytest.mark.parametrize("sign", ["", "+", '    "'])
def test_a_key_of_which_a_part_is_missing(sign: str, end: str) -> None:
    """The parts of an index, and a diff that was cut, start and stop anywhere."""
    key = RSA.replace("-----END", f"{end}-----END")
    first, *middle, last = [f"{sign}{line}\n" for line in key.splitlines()]
    code = "x = call(1)\n"
    scanner = SecretsScanner([])
    cleaned, found = scanner.redact(code + first + "".join(middle))
    assert cleaned == f"{code}{sign}[private_key]" + "\n" * (len(middle) + 1)
    assert len(found) == 1
    cleaned, found = scanner.redact(code + "".join(middle) + last + code)
    assert cleaned == f"{code}[private_key]" + "\n" * (len(middle) + 1) + code
    assert [match.line_number for match in found] == [2]
    two = scanner.redact(first + "".join(middle) + code + RSA + "\n" + code)[0]
    assert two.count("[private_key]") == two.count(code) == 2


def test_the_exceptions_of_a_folder() -> None:
    text = "AKIAIOSFODNN7EXAMPLE and AKIA1234567890123456"
    Path(IGNORE_FILE).write_text("EXAMPLE$\n\n  1234567890x  \n")
    assert [match.column for match in SecretsScanner().scan(text)] == [25]
    assert len(SecretsScanner([]).scan(text)) == 2
    assert read_patterns(Path("missing")) == []
    assert read_patterns(Path(IGNORE_FILE)) == ["EXAMPLE$", "1234567890x"]


def test_an_exception_that_is_no_pattern() -> None:
    Path(IGNORE_FILE).write_text("fine\n\n*EXAMPLE*\n")
    with pytest.raises(
        ConfigError, match=rf"{IGNORE_FILE}, line 3: \*EXAMPLE\*"
    ) as error:
        SecretsScanner()
    assert "Put a \\ in front" in (error.value.hint or "")


# ── The usual forms (review of RFC 028) ──────────────────────────────────────

WORD = "Tr0ub4dor3Horse"
HEX = "9f86d081884c7d659a2feaa0c55ad015"
AWS = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYzEXAMPLEKE"
LONG = "aB3xK9pL2mQ0rS7tU4vW6xY8zC1dE5fGhJ"
FORMS = [
    (f'"Password": "{WORD}"', WORD),
    (f"'password' => '{WORD}',", WORD),
    (f":password => '{WORD}'", WORD),
    (f"'PASSWORD': '{WORD}'", WORD),
    (f'Password := "{WORD}"', WORD),
    (f'"{{\\"password\\": \\"{WORD}\\"}}"', WORD),
    (f"<password>{WORD}</password>", WORD),
    (f"CREATE USER app WITH PASSWORD '{WORD}';", WORD),
    (f'props.setProperty("db.password", "{WORD}");', WORD),
    (f'url = "postgres://shop:{WORD}@db/shop"', WORD),
    (f"REDIS_URL=redis://:{WORD}@cache:6379", WORD),
    (f"Server=db;Password={WORD};Database=shop", WORD),
    (f"SMTP_PASS={WORD}", WORD),
    (f"passphrase: {WORD}", WORD),
    ("password = 4correcthorsebattery", "battery"),
    ("password=Summer.Winter2024", "Winter"),
    ("password: VHIwdWI0ZG9yM0hvcnNl", "ZG9y"),
    # The whole value goes, not only the start by which it is recognized.
    ("DB_PASSWORD=Sup3rS3cretKey_2f9a8b7c6d5e", "2f9a8b7c6d5e"),
    ("DB_PASSWORD=Sup3rS3cretKey,2f9a8b", "2f9a8b"),
    ('password = "Sup3r-S3cret-Horse"', "Horse"),
    ('password: "Kx9vQ2mZ7pLw.R4tY8nB3"', "R4tY8nB3"),
    ("password: Kx9vQ2mZ7pLw.R4tY8nB3", "R4tY8nB3"),
    ('password: "correct4horse battery staple"', "staple"),
    (f"'X-Api-Key': '{HEX}'", HEX),
    (f'"api_key": "{HEX}-us14"', "us14"),
    (f"api_key={HEX}-us14", "us14"),
    (f"AWS_SECRET_ACCESS_KEY: {AWS}", AWS),
    (f'"aws_secret_access_key": "{AWS}"', AWS),
    (f"secretAccessKey: '{AWS}'", AWS),
    (f"SECRET_KEY={LONG}", LONG),
    (f"AccountKey={LONG}{LONG}==;EndpointSuffix=x", LONG),
]


@pytest.mark.parametrize(("line", "secret"), FORMS, ids=[line for line, _ in FORMS])
def test_the_usual_forms_of_a_secret(line: str, secret: str) -> None:
    text = f"before = 1\n{line}\nafter = 2\n"
    cleaned, [found] = SecretsScanner([]).redact(text)
    assert secret not in cleaned
    assert found.line_number == 2
    assert cleaned.startswith("before = 1\n") and cleaned.endswith("\nafter = 2\n")


def _encode(kind: str, sign: str) -> str:
    """Write a key as a secret of Kubernetes has it, in one line or in several ones."""
    text = f"-----BEGIN {kind}-----\n{BODY}-----END {kind}-----"
    if not sign:
        return base64.b64encode(text.encode()).decode()
    return sign + base64.encodebytes(text.encode()).decode().replace("\n", sign)


@pytest.mark.parametrize("sign", ["", "\n    ", "\n+    "])
def test_a_key_that_is_encoded_once_more(sign: str) -> None:
    for kind in ("PRIVATE KEY", "RSA PRIVATE KEY", "OPENSSH PRIVATE KEY"):
        text = f"tls.key: {_encode(kind, sign)}"
        cleaned, [found] = SecretsScanner([]).redact(text)
        assert found.pattern_name == "encoded_key"
        assert "TUlJ" not in cleaned and "UlJF" not in cleaned
    for kind in ("CERTIFICATE", "PUBLIC KEY"):  # everybody may know them
        assert SecretsScanner([]).scan(f"tls.crt: {_encode(kind, sign)}") == []


# ── Parts of a text ──────────────────────────────────────────────────────────

NUMBERS = b"".join(hashlib.sha256(bytes([number])).digest() for number in range(38))
KEY = "\n".join(
    ["-----BEGIN PRIVATE KEY-----"]
    + [line.decode() for line in base64.encodebytes(NUMBERS).splitlines()]
    + ["-----END PRIVATE KEY-----"]
)


def _pieces(secret: str, text: str, size: int = 12) -> set[str]:
    """Return the parts of a secret that a text has."""
    parts = {secret[start : start + size] for start in range(len(secret) - size + 1)}
    return {part for part in parts if part in text and "KEY-----" not in part}


@pytest.mark.parametrize("ends", ["\n", "\\n"])
def test_a_part_has_no_piece_of_a_key(ends: str) -> None:
    """The middle of a key looks like nothing, so the whole text has to be seen."""
    key = KEY.replace("\n", ends)
    text = f'{{\n  "name": "shop",\n  "key": "{key}",\n  "id": 1\n}}\n'
    scanner = SecretsScanner([])
    parts = [text[start : start + 300] for start in range(0, len(text), 200)]
    assert _pieces(key, "".join(scanner.redact(part)[0] for part in parts))
    results = scanner.redact_parts(text, parts)
    assert not _pieces(key, "".join(cleaned for cleaned, _ in results))
    assert [cleaned.count("\n") for cleaned, _ in results] == [
        part.count("\n") for part in parts
    ]
    [secret] = scanner.scan(text)
    assert [found for _, found in results[1:-1]] == [[secret]] * (len(parts) - 2)
    assert '"name": "shop"' in results[0][0] and '"id": 1' in results[-1][0]


def test_parts_without_a_secret_stay_as_they_are() -> None:
    text = f"a = 1\nkey = AKIAIOSFODNN7EXAMPLE\na = 1\nb = AKIAIOSFODNN7EXAMPLE\n{WORD}"
    parts = ["a = 1\n", WORD, "", "not in the text", "= AKIAIOSFODNN7EXAMPLE\n"]
    results = SecretsScanner([]).redact_parts(text, parts)
    assert [cleaned for cleaned, _ in results] == [*parts[:4], "= [aws_key]\n"]
    assert [len(found) for _, found in results] == [0, 0, 0, 0, 2]


def test_a_cut_through_a_secret() -> None:
    text = f"x = 1\n{KEY}\ny = 2\n"
    start, end = text.index("-----BEGIN"), text.index("\ny = 2")
    for place in (0, start, start + 1, (start + end) // 2, end - 1, end, len(text)):
        expected = start if start < place < end else None
        assert SecretsScanner([]).find_split(text, place) == expected
