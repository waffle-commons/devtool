"""The commands and services work with every provider, so they never name one (RFC 028).

What depends on a provider belongs to its adapter in ``utils/providers/``, or to its data
in ``config/providers.py``.
"""

import re
from pathlib import Path

import pytest

import devtool
from devtool.config.providers import PRESETS, PROVIDER_TYPES

ROOT = Path(devtool.__file__).parent
FILES = [
    *(ROOT / "commands").glob("*.py"),
    *(ROOT / "services").glob("*.py"),
    *(ROOT / name for name in ("container.py", "main.py", "stream.py", "view.py")),
]
# These are ordinary words too: a sentence may contain them.
WORDS = {"fireworks", "inprocess", "together"}
# Vendors, models and programs that are not a name in the config.
OTHERS = (
    "agy azure bedrock chatgpt codex copilot gemma google gpt kimi llama meta-llama mlx "
    "nomic nvidia phi qwen"
).split()
NAMES = {*PRESETS, *PROVIDER_TYPES, *OTHERS} - WORDS

# What cannot be avoided, and why.
EXCEPTIONS: dict[str, tuple[str, ...]] = {
    # The models and servers that a default value was measured with, and an example.
    "commands/rag.py": (
        "nomic-embed-text, embeddinggemma,",
        "qwen3-embedding",
        "for nomic-embed-text, 0.33",
    ),
    "services/budget.py": ("(Qwen 2.5, Gemma 4 and CodeGemma, measured on",),
    "services/rag_service.py": ("(TEI)",),
    # The old name of `devtool doctor`, which people have in their scripts.
    "main.py": ('app.command("debug-ollama", hidden=True)',),
    # The old name of `StreamProcessor`, for code that imports it.
    "stream.py": ("class OllamaStreamProcessor:",),
    # The built-in provider passes the work for some models on to a cloud of its own. The
    # name of that cloud is data from the config package.
    "services/routing.py": (
        "OLLAMA_CLOUD",
        '"openai/gpt-oss-20b"',  # the example is about names with a slash
        "ollama = config.provider(BUILTIN_PROVIDER)",
        "if ollama and ollama.locality",
    ),
}


def _find_names(text: str) -> list[str]:
    """Return the names in a line, also inside of others: ``OllamaClient`` has one."""
    words = re.sub("(?<=[a-z0-9])(?=[A-Z])", " ", text)  # MyAgyTool → My Agy Tool
    text = f"{text} {words}".lower()
    found = [name for name in NAMES if re.search(_to_pattern(name), text)]
    return sorted(found)


def _to_pattern(name: str) -> str:
    """Return what finds a name. A short one can be a part of an ordinary word.

    There is "nomic" in "economical", and "phi" in "philosophy".
    """
    start = "(?<![a-z])" if len(name) < 6 else ""
    end = "(?![a-z])" if len(name) < 5 else ""
    return start + re.escape(name) + end


@pytest.mark.parametrize("file", FILES, ids=lambda file: str(file.relative_to(ROOT)))
def test_no_provider_is_named(file: Path) -> None:
    text = file.read_text()
    for allowed in EXCEPTIONS.get(str(file.relative_to(ROOT)), ()):
        assert allowed in text, "this exception is not needed anymore"
        text = text.replace(allowed, "")
    lines = enumerate(text.splitlines(), 1)
    found = {number: line.strip() for number, line in lines if _find_names(line)}
    assert found == {}


@pytest.mark.parametrize(
    "line, names",
    [
        ("Ask Ollama for it", ["ollama"]),
        ("def _ollama_url() -> str:", ["ollama"]),
        ("model: OllamaLanguageModel", ["ollama"]),
        ("return MyOpenAIClient()", ["openai"]),
        ('if provider.type == "claude_code":', ["claude_code"]),
        ('command = ["agy", "-p"]', ["agy"]),
        ("return MyAgyTool()", ["agy"]),
        ('model = "gpt-oss:20b"', ["gpt"]),
        ("LLAMA_PORT = 1", ["llama"]),
        ("Both work together: this is an economical philosophy", []),
        ("The runner of a job starts Docker", []),
    ],
)
def test_the_search_finds_names(line: str, names: list[str]) -> None:
    assert _find_names(line) == names
