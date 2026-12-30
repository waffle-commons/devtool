"""What may leave this machine, and in which form (RFC 028 §7).

The guard stands in front of every model that runs elsewhere. It decides, and never
prints: the commands show what is sent, and ask the user.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace

from ..config.model import PrivacyConfig
from ..errors import ConfirmationRequired, SecretsDetectedError
from ..interfaces import (
    ChatRequest,
    Completion,
    IEmbeddingModel,
    ILanguageModel,
    StreamEvent,
)
from ..utils.anonymizer import Anonymizer
from ..utils.secrets_scanner import IGNORE_FILE, SecretMatch, SecretsScanner
from .budget import estimate_tokens

_MAX_LISTED = 5


@dataclass(frozen=True)
class Outgoing:
    """Texts in the form in which they may leave.

    ``secrets`` is the number of those that were left out. ``requests`` is how often the
    texts are sent.
    """

    texts: Mapping[str, str]
    secrets: int = 0
    anonymized: bool = False
    requests: int = 1

    @property
    def size(self) -> int:
        """The number of bytes in one request."""
        return sum(len(text.encode()) for text in self.texts.values())

    @property
    def tokens(self) -> int:
        """About how many tokens a model counts in all requests."""
        return self.requests * sum(map(estimate_tokens, self.texts.values()))


class EgressGuard:
    """Applies the privacy rules to what is sent.

    Args:
        privacy: The rules.
        scanner: Finds the secrets.
        anonymizer: Replaces names and addresses, the same ones by the same placeholders.
            It is only used if the rules say so.
        is_confirmed: Tells whether the user agreed to send large texts in this run.
        project_exceptions: Whether the project has a list of harmless values. It does
            not count here, which the user has to know.
    """

    def __init__(
        self,
        privacy: PrivacyConfig,
        scanner: SecretsScanner,
        anonymizer: Anonymizer,
        is_confirmed: Callable[[], bool],
        project_exceptions: bool = False,
    ) -> None:
        self._privacy = privacy
        self._scanner = scanner
        self._anonymizer = anonymizer
        self._is_confirmed = is_confirmed
        self._project_exceptions = project_exceptions

    def screen(
        self,
        texts: Mapping[str, str | None],
        receiver: str,
        *,
        requests: int = 1,
        exact: bool = False,
    ) -> Outgoing:
        """Return *texts* as they may be sent.

        Args:
            texts: What each one is, for the messages, and the text itself.
            receiver: The name of the model that gets them.
            requests: How often they are sent.
            exact: Whether the answer only makes sense if the model sees the texts as
                they are, so that nothing in them can be replaced.

        Raises:
            SecretsDetectedError: If there is a secret in them that may not be left out.
        """
        found: dict[str, list[SecretMatch]] = {}
        cleaned: dict[str, str] = {}
        for name, text in texts.items():
            if text:
                cleaned[name], found[name] = self._scanner.redact(text)
        if any(found.values()) and (exact or self._privacy.scan_secrets == "block"):
            raise self._refuse(found, receiver, exact)
        if self._privacy.anonymize:
            for name, text in cleaned.items():
                cleaned[name] = self._anonymizer.anonymize(text)
        count = sum(map(len, found.values()))
        return Outgoing(cleaned, count, self._privacy.anonymize, requests)

    def needs_confirmation(self, outgoing: Outgoing, margin: int = 0) -> bool:
        """Tell whether the user must agree first, because this is a lot.

        Args:
            outgoing: What is about to be sent.
            margin: Tokens that will be added to each request.
        """
        tokens = outgoing.tokens + outgoing.requests * margin
        is_large = tokens > self._privacy.confirm_above_tokens
        return is_large and not self._is_confirmed()

    def refuse_unconfirmed(self, outgoing: Outgoing, receiver: str) -> None:
        """Stop, unless the user agreed or does not have to.

        Raises:
            ConfirmationRequired: If the user has to agree.
        """
        if self.needs_confirmation(outgoing):
            raise self.ask_for_consent(outgoing, receiver)

    def ask_for_consent(
        self, outgoing: Outgoing, receiver: str
    ) -> ConfirmationRequired:
        """Return the error for a large text that nobody can be asked about."""
        limit = self._privacy.confirm_above_tokens
        return ConfirmationRequired(
            f"This would send about {outgoing.tokens:,} tokens to {receiver}. Above "
            f"{limit:,}, devtool asks first.",
            hint="Add --yes to send them, or choose fewer files. The limit is "
            "confirm_above_tokens under [privacy].",
        )

    def _refuse(
        self, found: Mapping[str, list[SecretMatch]], receiver: str, exact: bool
    ) -> SecretsDetectedError:
        """Return the error that says where the secrets are, but not what they are."""
        places = [
            f"{match.pattern_name} in line {match.line_number} of {name}"
            for name, matches in found.items()
            for match in matches
        ]
        listed = ", ".join(places[:_MAX_LISTED])
        if len(places) > _MAX_LISTED:
            listed += f" and {len(places) - _MAX_LISTED} more"
        hint = "Remove it from the code. If it is harmless, add a pattern for it to "
        hint += f"~/{IGNORE_FILE}."
        if self._project_exceptions:
            hint += (
                " The one of the project does not count for what leaves this machine."
            )
        if not exact:
            hint += ' With scan_secrets = "redact" under [privacy] in your own config, '
            hint += "devtool sends the text without it."
        return SecretsDetectedError(
            f"Nothing was sent to {receiver}, because this looks like a secret: {listed}.",
            hint=hint,
        )

    def clean(self, text: str) -> str:
        """Return *text* without its secrets, whatever the rules say about them."""
        cleaned = self._scanner.redact(text)[0]
        return (
            self._anonymizer.anonymize(cleaned) if self._privacy.anonymize else cleaned
        )


class GuardedLanguageModel(ILanguageModel):
    """A model on another machine, which only gets what the guard lets through.

    Args:
        model: The model itself.
        get_guard: Returns what decides about each text, with the rules of that moment.
        receiver: The name of the model in messages.
        check_route: Raises an error if the privacy rules forbid this model.
    """

    def __init__(
        self,
        model: ILanguageModel,
        get_guard: Callable[[], EgressGuard],
        receiver: str,
        check_route: Callable[[], None],
    ) -> None:
        self.info = model.info
        self._model = model
        self._get_guard = get_guard
        self._receiver = receiver
        self._check_route = check_route

    def stream_events(self, request: ChatRequest) -> Iterator[StreamEvent]:
        """Answer step by step, once the request may leave."""
        return self._model.stream_events(self._admit(request))

    def complete(self, request: ChatRequest) -> Completion:
        """Answer in one piece, once the request may leave."""
        return self._model.complete(self._admit(request))

    def _admit(self, request: ChatRequest) -> ChatRequest:
        """Return the request as it may be sent.

        Raises:
            PolicyError: If it may not be sent at all.
        """
        self._check_route()
        texts = {
            "the instructions": request.system,
            **{f"message {i}": m.content for i, m in enumerate(request.messages, 1)},
        }
        guard = self._get_guard()
        outgoing = guard.screen(texts, self._receiver)
        guard.refuse_unconfirmed(outgoing, self._receiver)
        messages = tuple(
            replace(message, content=outgoing.texts.get(f"message {i}", ""))
            for i, message in enumerate(request.messages, 1)
        )
        system = outgoing.texts.get("the instructions", "")
        return replace(request, system=system, messages=messages)


class GuardedEmbeddingModel(IEmbeddingModel):
    """A model for embeddings on another machine, which never gets a secret.

    Nobody reads an embedding, so a secret can always be left out. Refusing the text
    would make it impossible to index a repository with a single test key in it.

    Args:
        model: The model itself.
        get_guard: Returns what cleans each text, with the rules of that moment.
        check_route: Raises an error if the privacy rules forbid this model.
    """

    def __init__(
        self,
        model: IEmbeddingModel,
        get_guard: Callable[[], EgressGuard],
        check_route: Callable[[], None],
    ) -> None:
        self.info = model.info
        self._model = model
        self._get_guard = get_guard
        self._check_route = check_route

    def embed(self, text: str) -> list[float]:
        """Return the embedding of *text* without its secrets."""
        self._check_route()
        return self._model.embed(self._get_guard().clean(text))

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per text, in the same order."""
        self._check_route()
        return self._model.embed_batch([self._get_guard().clean(t) for t in texts])

    def embed_start(self, text: str) -> tuple[list[float], bool]:
        """Return the vector of as much of *text* as the model reads.

        The secrets go before the end does: half of one does not look like a secret.
        """
        self._check_route()
        return self._model.embed_start(self._get_guard().clean(text))
