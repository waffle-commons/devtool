"""Generation service — turns each devtool task into a prompt and a model's answer.

Prompts come from prompts.py and models from the DI container. Commands get this service
from the container too, and never talk to a model directly.
"""

from dataclasses import replace
from typing import Callable, Iterable, Iterator, Optional

from ..config.model import GENERATION_PURPOSES
from ..errors import EmptyAnswerError
from ..interfaces import ChatRequest, Completion, ILanguageModel, StreamEvent
from ..prompts import (
    commit_prompt,
    docgen_prompt,
    gen_test_prompt,
    identify_external_calls_prompt,
    pre_review_prompt,
    rag_ask_prompt,
    repo_architect_prompt,
    sec_audit_prompt,
    summarize_file_prompt,
)

# The smallest question, for a test of a provider.
TEST_QUESTION = "Reply with OK."


class GenerationService:
    """Builds the prompt of each devtool task and sends it to the right model.

    Every answer has text, reasoning aside. Otherwise a ``DevtoolError`` is raised: at
    once for a whole answer, and while a stream is consumed.

    Args:
        get_model: Returns the model for a purpose: ``fast``, ``coding``, ``review`` or
            ``default``. It is only called for the purposes that are used.
    """

    def __init__(self, get_model: Callable[[str], ILanguageModel]) -> None:
        self._get_model = get_model

    # ── Commit ───────────────────────────────────────────────────────────

    def generate_commit_message(self, diff: str) -> Completion:
        """Generate a Conventional Commits message from a staged diff."""
        return self._complete("fast", *commit_prompt(diff))

    # ── Pre-Review ───────────────────────────────────────────────────────

    def pre_review_stream(
        self,
        diff: str,
        rag_context: Optional[str] = None,
        fix_mode: bool = False,
    ) -> Iterator[StreamEvent]:
        """Stream a code review analysis."""
        prompts = pre_review_prompt(diff, rag_context=rag_context, fix_mode=fix_mode)
        return self._stream("review", *prompts)

    # ── Security Audit ───────────────────────────────────────────────────

    def identify_external_calls(self, code: str) -> list[str]:
        """Identify external function/method calls in code.

        Used in the first pass of the two-pass sec-audit RAG flow.

        Args:
            code: Source code to analyze.

        Returns:
            The names of the functions/methods that the code calls but does not define.

        Raises:
            DevtoolError: If the model could not answer.
        """
        answer = self._complete("fast", *identify_external_calls_prompt(code))
        names = [line.strip() for line in answer.text.splitlines()]
        return [name for name in names if name and name.upper() != "NONE"]

    def sec_audit_stream(
        self,
        code: str,
        rag_context: Optional[str] = None,
        fix_mode: bool = False,
    ) -> Iterator[StreamEvent]:
        """Stream an OWASP-focused security audit."""
        prompts = sec_audit_prompt(code, rag_context=rag_context, fix_mode=fix_mode)
        return self._stream("review", *prompts)

    # ── Documentation Generation ─────────────────────────────────────────

    def docgen_stream(
        self,
        source_code: str,
        doc_type: str,
        language: str,
        context_hint: str = "",
        existing_doc: Optional[str] = None,
    ) -> Iterator[StreamEvent]:
        """Stream Diataxis documentation generation."""
        prompts = docgen_prompt(
            source_code,
            doc_type,
            language,
            context_hint=context_hint,
            existing_doc=existing_doc,
        )
        return self._stream("coding", *prompts)

    # ── Test Generation ──────────────────────────────────────────────────

    def testgen_stream(
        self,
        source_code: str,
        language: str,
        framework: str,
        existing_test_content: Optional[str] = None,
        rag_context: Optional[str] = None,
    ) -> Iterator[StreamEvent]:
        """Stream unit test generation."""
        prompts = gen_test_prompt(
            source_code,
            language,
            framework,
            existing_test_content=existing_test_content,
            rag_context=rag_context,
        )
        return self._stream("coding", *prompts)

    # ── Repository Analysis ──────────────────────────────────────────────

    def summarize_file(self, content: str) -> Completion:
        """Summarize a single file (Map phase of repo-analysis)."""
        return self._complete("fast", *summarize_file_prompt(content))

    def repo_architect_stream(self, tree: str, summaries: str) -> Iterator[StreamEvent]:
        """Stream the architecture report (Reduce phase)."""
        return self._stream("default", *repo_architect_prompt(tree, summaries))

    # ── RAG Ask ──────────────────────────────────────────────────────────

    def rag_ask_stream(
        self, question: str, context_block: str
    ) -> Iterator[StreamEvent]:
        """Stream a RAG-powered answer."""
        return self._stream("default", *rag_ask_prompt(question, context_block))

    # ── Generic Text Generation ──────────────────────────────────────────

    def generate_text(
        self, prompt: str, system: str, purpose: str = "default"
    ) -> Completion:
        """Generate text using a specific model based on purpose.

        Args:
            prompt: The user prompt.
            system: The system prompt.
            purpose: Model selection ('fast', 'coding', 'review', 'default').

        Returns:
            The generated text, and whether it is complete.

        Raises:
            DevtoolError: If the model could not answer.
        """
        known = purpose if purpose in GENERATION_PURPOSES else "default"
        return self._complete(known, system, prompt)

    # ── Tests of a provider ──────────────────────────────────────────────

    def try_out(self, purpose: str) -> Iterator[StreamEvent]:
        """Stream a tiny answer, which shows whether a model works and what it sends."""
        return self._stream(purpose, "You are a helpful assistant.", TEST_QUESTION)

    # ── Model calls ──────────────────────────────────────────────────────

    def _complete(self, purpose: str, system: str, prompt: str) -> Completion:
        request = ChatRequest.single_turn(system, prompt)
        model = self._get_model(purpose)
        answer = model.complete(request)
        self._require_text(answer, model, purpose)
        return replace(answer, text=answer.text.strip())

    def _stream(self, purpose: str, system: str, prompt: str) -> Iterator[StreamEvent]:
        """Ask at once, so that a request which may not be sent fails before the display."""
        model = self._get_model(purpose)
        events = model.stream_events(ChatRequest.single_turn(system, prompt))
        return self._watch(events, model, purpose)

    def _watch(
        self, events: Iterable[StreamEvent], model: ILanguageModel, purpose: str
    ) -> Iterator[StreamEvent]:
        seen: list[StreamEvent] = []
        for event in events:
            seen.append(event)
            yield event
        self._require_text(Completion.from_events(seen), model, purpose)

    def _require_text(
        self, answer: Completion, model: ILanguageModel, purpose: str
    ) -> None:
        if answer.text.strip():
            return
        info = model.info
        message = f"{info.model} returned an empty answer."
        hint = "Try again. If it keeps happening, use another model."
        if answer.cut:
            message = f"{info.model} {answer.cut.cause} before it could answer."
            hint = answer.cut.advice
        if answer.stop_reason == "length":  # its reasoning has used all of it
            hint = (
                "Use a model that reasons less, or raise its output limit: "
                f"max_output_tokens under [options.{purpose}] in .devtool.toml."
            )
        raise EmptyAnswerError(
            message, provider_name=info.provider_name, model=info.model, hint=hint
        )
