"""Clause-boundary text aggregator for lower Time-to-First-Audio (TTFA) TTS."""

from collections.abc import AsyncIterator

from pipecat.utils.text.base_text_aggregator import Aggregation, BaseTextAggregator, TextType

_SENTENCE_ENDINGS = frozenset({".", "!", "?", "।"})
_CLAUSE_ENDINGS = frozenset({",", ";", ":", "—", "–"})


class ClauseTextAggregator(BaseTextAggregator):
    """Aggregate streamed LLM tokens into clause- or sentence-sized TTS chunks.

    Splits immediately on sentence terminators once followed by whitespace
    (avoiding breaks inside decimals like ``3.14``), and splits on clause
    punctuation (``,``, ``;``, ``:``, ``—``, ``–``) once at least ``min_chars``
    characters have been buffered.
    """

    def __init__(
        self,
        *,
        min_chars: int = 20,
        language: str | None = None,
    ) -> None:
        super().__init__(aggregation_type=TextType.SENTENCE, language=language)
        self._min_chars = max(1, min_chars)
        self._buffer = ""
        self._pending_kind: str | None = None

    @property
    def text(self) -> Aggregation:
        """Return the text currently buffered."""
        return Aggregation(text=self._buffer.strip(), type=TextType.SENTENCE)

    async def aggregate(self, text: str) -> AsyncIterator[Aggregation]:
        """Consume streamed text and yield completed clause/sentence chunks."""
        for char in text:
            if self._pending_kind is not None:
                if char.isspace():
                    chunk = self._buffer.strip()
                    should_emit = chunk and (
                        self._pending_kind == "sentence" or len(chunk) >= self._min_chars
                    )
                    self._pending_kind = None
                    if should_emit:
                        self._buffer = ""
                        yield Aggregation(text=chunk, type=TextType.SENTENCE)
                        continue
                else:
                    self._pending_kind = None

            self._buffer += char
            if char in _SENTENCE_ENDINGS:
                self._pending_kind = "sentence"
            elif char in _CLAUSE_ENDINGS:
                self._pending_kind = "clause"

    async def flush(self) -> Aggregation | None:
        """Emit any remaining buffered text at the end of an LLM response."""
        chunk = self._buffer.strip()
        self._buffer = ""
        self._pending_kind = None
        if not chunk:
            return None
        return Aggregation(text=chunk, type=TextType.SENTENCE)

    async def handle_interruption(self) -> None:
        """Discard any pending text when the user interrupts the bot."""
        await self.reset()

    async def reset(self) -> None:
        """Clear accumulated text and boundary state."""
        self._buffer = ""
        self._pending_kind = None
