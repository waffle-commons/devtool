"""Steps shared by the commands that ask a model."""

from typing import Iterable

from rich.console import Console

from ..config import Config
from ..interfaces import StreamEvent
from ..stream import StreamProcessor
from ..view import ReviewRenderer


def render_answer(
    events: Iterable[StreamEvent], config: Config, console: Console
) -> str:
    """Show an answer while it streams, then return it without its reasoning."""
    states = StreamProcessor().process(events)
    return ReviewRenderer(config, console).render_live_stream(states).final
