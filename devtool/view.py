from typing import Iterable

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from .config import Config
from .errors import DevtoolError
from .stream import ReviewState


class ReviewRenderer:
    """Manages the UI presentation layer for code reviews."""

    def __init__(self, config: Config, console: Console):
        self.config = config
        self.console = console

    def _generate_ui(self, state: ReviewState) -> RenderableType:
        """Constructs Rich elements dynamically based on state."""
        elements: list[Panel | Markdown] = []
        if state.thinking and self.config.show_thoughts:
            think_text = Text(state.thinking, style="dim cyan italic")
            elements.append(
                Panel(
                    think_text,
                    title="[dim cyan]AI Thinking Process[/dim cyan]",
                    border_style="dim cyan",
                )
            )

        if state.final:
            elements.append(Markdown(state.final))

        if not elements:
            return Text("Waiting for response...", style="dim")

        return Group(*elements)

    def render_live_stream(self, states: Iterable[ReviewState]) -> ReviewState:
        """Consume state transitions and render to terminal using Live context."""
        final_state = ReviewState()
        try:
            with Live(
                self._generate_ui(final_state),
                console=self.console,
                refresh_per_second=10,
            ) as live:
                for state in states:
                    live.update(self._generate_ui(state))
                    final_state = state
        except DevtoolError:
            self.end_line()
            raise
        return final_state

    def end_line(self) -> None:
        """Make sure that what follows the answer, such as an error, has its own line."""
        if not self.console.is_terminal:  # Live leaves its last line open there
            self.console.line()
