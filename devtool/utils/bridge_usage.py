"""What the user should know about the programs that work on a plan (RFC 028, R4).

Whoever talks to the user says so with :func:`listen`. This module only finds out what
there is to say: it never prints.
"""

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from ..config.providers import ProviderConfig
from .private_files import state_dir, write_private

MANY_CALLS = 20

_calls: Counter[str] = Counter()
_listeners: list[Callable[[str], None]] = []


def listen(tell: Callable[[str], None]) -> None:
    """Pass what happens during the calls to *tell*, and to nobody else."""
    _listeners[:] = [tell]


def tell(message: str) -> None:
    """Tell the user something that stops nothing."""
    for listener in _listeners:
        listener(message)


def count_call(title: str) -> None:
    """Count a call to the program called *title*, and warn once if there are many."""
    _calls[title] += 1
    if _calls[title] == MANY_CALLS + 1:
        tell(
            f"This is call number {_calls[title]} to {title} since the start of this "
            "command. Each one counts toward the limits of your plan."
        )


def find_notice(provider: ProviderConfig) -> str:
    """Return what to say before the first use of a bridge, or "" if there is nothing.

    Args:
        provider: Any provider. Only bridges have such a notice.
    """
    bridge = provider.bridge
    if not bridge or provider.type in _read_shown():
        return ""
    return (
        f"{provider.name} starts {bridge.title}, which works on the plan of your account. "
        "This is experimental: its vendor can change the program, or what it allows, at "
        f"any time. {bridge.data_use} The terms are on {bridge.terms}. This message "
        "appears only once."
    )


def remember_notice(provider: ProviderConfig) -> None:
    """Remember that the user has seen the notice for *provider*.

    If that is not possible, the notice appears again next time.
    """
    text = json.dumps(sorted({*_read_shown(), provider.type})) + "\n"
    try:
        write_private(_notice_file(), text)
    except OSError:
        return


def _notice_file() -> Path:
    return state_dir() / "notices.json"


def _read_shown() -> set[str]:
    """Return the types whose notice was shown. A damaged file means none."""
    try:
        shown = json.loads(_notice_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    return {str(name) for name in shown} if isinstance(shown, list) else set()
