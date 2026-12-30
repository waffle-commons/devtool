"""The command line tools that devtool can ask on the plan of the user (RFC 028, R4).

They belong to their vendors and sign in by themselves: devtool never sees how. What is
said here about their terms was read on the official pages on 2026-12-30.
"""

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Bridge:
    """One of these tools.

    ``host`` names the service in messages and in the audit log. The tool itself decides
    which servers it talks to. ``data_use`` is a sentence about what the vendor may do
    with the text that it gets.
    """

    title: str
    binary: str
    host: str
    terms: str
    data_use: str


BRIDGES: Mapping[str, Bridge] = {
    "claude_code": Bridge(
        title="Claude Code",
        binary="claude",
        host="api.anthropic.com",
        terms="https://code.claude.com/docs/en/legal-and-compliance",
        data_use="With a personal plan, Anthropic may use what you send to train its "
        "models, if the settings of your account allow it.",
    ),
    "antigravity": Bridge(
        title="Antigravity",
        binary="agy",
        host="antigravity.google",
        terms="https://antigravity.google/terms",
        data_use="Google may use what you send to improve its products, depending on the "
        "settings of your account, and asks you not to send confidential information.",
    ),
}
