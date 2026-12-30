"""What may leave this machine, and in which form (RFC 028 §7).

The guard stands in front of every model that runs elsewhere. It decides, and never
prints: the commands show what is sent, and ask the user.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace

from ..config.model import PrivacyConfig
from ..errors import ConfirmationRequired, PlaceholderError, SecretsDetectedError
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

    ``secrets`` is the number of those that were left out. Each of the ``requests`` has all
    texts, but those that ``once`` names are only in one of them. ``added`` is about how
    many tokens each request has besides the texts.
    """

    texts: Mapping[str, str]
    secrets: int = 0
    anonymized: bool = False
    requests: int = 1
    once: frozenset[str] = frozenset()
    added: int = 0

    @property
    def size(self) -> int:
        """The number of bytes that the texts have in all requests."""
        return self._add_up(lambda text: len(text.encode()))

    @property
    def tokens(self) -> int:
        """About how many tokens a model counts in all requests."""
        return self._add_up(estimate_tokens) + self.requests * self.added

    def _add_up(self, measure: Callable[[str], int]) -> int:
        return sum(
            measure(text) * (1 if name in self.once else self.requests)
            for name, text in self.texts.items()
        )


class EgressGuard:
    """Applies the privacy rules to what is sent.

    Args:
        privacy: The rules.
        scanner: Finds the secrets.
        anonymizer: Replaces names and addresses, the same ones by the same placeholders.
            It is only needed if the rules say so.
        is_confirmed: Tells whether the user agreed to send large texts in this run.
        project_exceptions: Whether the project has a list of harmless values. It does
            not count here, which the user has to know.
    """

    def __init__(
        self,
        privacy: PrivacyConfig,
        scanner: SecretsScanner,
        anonymizer: Anonymizer | None,
        is_confirmed: Callable[[], bool],
        project_exceptions: bool = False,
    ) -> None:
        self._privacy = privacy
        self._scanner = scanner
        self._anonymizer = anonymizer if privacy.anonymize else None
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
                cleaned[name], found[name] = self._scanner.redact(_drop_nulls(text))
        if any(found.values()) and (exact or self._privacy.scan_secrets == "block"):
            raise self._refuse(found, receiver, exact)
        if self._anonymizer:
            for name, text in cleaned.items():
                cleaned[name] = self._anonymizer.anonymize(text)
        count = sum(map(len, found.values()))
        return Outgoing(cleaned, count, self._privacy.anonymize, requests)

    def needs_confirmation(self, outgoing: Outgoing) -> bool:
        """Tell whether the user must agree first, because this is a lot."""
        is_large = outgoing.tokens > self._privacy.confirm_above_tokens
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

    def screen_parts(self, name: str, whole: str, parts: Sequence[str]) -> list[str]:
        """Return parts of a file as they may be sent. See :meth:`clean_parts`.

        Args:
            name: The file, for the messages.
            whole: What it contains.
            parts: What was cut out of it.

        Raises:
            SecretsDetectedError: If one of them has a secret that may not be left out, or
                a piece of it.
        """
        results = self._scanner.redact_parts(whole, parts)
        found = {match for _, matches in results for match in matches}
        if found and self._privacy.scan_secrets == "block":
            raise self._refuse({name: sorted(found, key=_get_line)}, "", exact=False)
        return [text for text, _ in results]

    def clean_parts(self, whole: str, parts: Sequence[str]) -> list[str]:
        """Return parts of a text without its secrets, whatever the rules say about them.

        A piece of a key does not look like one, so this needs the whole text.
        """
        return [text for text, _ in self._scanner.redact_parts(whole, parts)]

    def find_changes(
        self, documents: Mapping[str, str | None], receiver: str
    ) -> dict[str, PlaceholderError]:
        """Return an error for each document that a model would not see as it is.

        The model rewrites these files, so what is replaced on the way would be lost.

        Args:
            documents: The name of each file, and what is in it.
            receiver: The name of the model that gets them.

        Raises:
            SecretsDetectedError: If there is a secret in one of them, and the rules say
                that nothing is sent then.
        """
        sent = self.screen(documents, receiver).texts
        return {
            name: self._explain_change(name, text, receiver)
            for name, text in documents.items()
            if text and sent[name] != text
        }

    def _explain_change(self, name: str, text: str, receiver: str) -> PlaceholderError:
        """Return the error for a document in which something would be replaced."""
        secrets = self._scanner.scan(text)[:_MAX_LISTED]
        if secrets:
            listed = [f"{s.pattern_name} in line {s.line_number}" for s in secrets]
            what = f"what looks like a secret ({', '.join(listed)})"
            way_out = (
                "remove it from the file. If it is harmless, add a pattern for it "
            )
            way_out += f"to ~/{IGNORE_FILE}."
        else:
            what = "the names and addresses in it"
            way_out = "leave out --anonymize, or the setting anonymize."
        return PlaceholderError(
            f"{receiver} cannot update {name}: it would not see {what}, and write "
            "placeholders into your file.",
            hint=f"Use a model on this machine, or {way_out}",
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
        to = f" to {receiver}" if receiver else ""
        return SecretsDetectedError(
            f"Nothing was sent{to}, because this looks like a secret: {listed}.",
            hint=hint,
        )

    def clean(self, text: str) -> str:
        """Return *text* without its secrets, whatever the rules say about them."""
        cleaned = self._scanner.redact(_drop_nulls(text))[0]
        return self._anonymizer.anonymize(cleaned) if self._anonymizer else cleaned


def _drop_nulls(text: str) -> str:
    """Remove what stands between the letters if a file is not in UTF-8 but in UTF-16.

    No pattern for secrets matches such a text, although a model can read it.
    """
    return text.replace("\0", "")


def _get_line(match: SecretMatch) -> int:
    return match.line_number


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
