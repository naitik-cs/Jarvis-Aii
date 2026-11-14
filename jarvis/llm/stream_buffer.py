"""
Sentence streaming buffer for token-by-token LLM output.
Accumulates streamed tokens and emits complete, speech-ready sentences
to achieve minimal latency for speech synthesis.
"""

from collections.abc import Generator, Iterable
import re

# Punctuation that marks the boundary of a spoken sentence
_SENTENCE_END_RE = re.compile(r'([.?!]+(?:\s+|\n+|$))')
# Extended boundary for the first chunk to start speech sooner on clauses
_FIRST_CHUNK_RE = re.compile(r'([.?!,;]+(?:\s+|\n+|$))')

# Common abbreviations to avoid premature sentence splits
_ABBREVIATIONS = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.",
    "e.g.", "i.e.", "vs.", "etc.", "approx.", "est.", "fig.",
}


class SentenceStreamBufferer:
    """
    Buffers streaming token chunks and yields complete sentences.
    Preserves natural sentence boundaries for smooth TTS prosody.
    Emits the first chunk early at a comma or semicolon once it contains >= 6 words.
    """

    def __init__(self, min_sentence_chars: int = 10) -> None:
        self._buffer: list[str] = []
        self._min_sentence_chars = min_sentence_chars
        self._first_chunk_emitted = False

    def add_token(self, token: str) -> list[str]:
        """
        Adds a token to the internal buffer and returns a list of any completed sentences.
        """
        if not token:
            return []

        self._buffer.append(token)
        current_text = "".join(self._buffer)

        # Look for sentence boundary
        completed_sentences: list[str] = []
        search_pos = 0

        while True:
            regex = _SENTENCE_END_RE if self._first_chunk_emitted else _FIRST_CHUNK_RE
            match = regex.search(current_text, search_pos)
            if not match:
                break

            delim = match.group(1).strip()
            end_pos = match.end()
            candidate = current_text[:end_pos].strip()

            words = candidate.split()

            # For the first chunk only: emit early at comma or semicolon if >= 6 words
            if not self._first_chunk_emitted and any(c in delim for c in ",;"):
                if len(words) >= 6:
                    completed_sentences.append(candidate)
                    self._first_chunk_emitted = True
                    current_text = current_text[end_pos:].lstrip()
                    search_pos = 0
                    continue
                else:
                    search_pos = end_pos
                    continue

            # Check if this boundary was caused by an abbreviation or decimal number
            last_word = words[-1].lower() if words else ""

            # Check for abbreviation (e.g. "Dr.")
            if last_word in _ABBREVIATIONS:
                search_pos = end_pos
                continue

            # Check for decimal number (e.g. "3.14")
            if re.search(r'\d+\.\d*$', candidate):
                search_pos = end_pos
                continue

            # Valid sentence completed
            if len(candidate) >= self._min_sentence_chars or any(p in candidate for p in ".?!"):
                completed_sentences.append(candidate)
                self._first_chunk_emitted = True
                # Remainder of text becomes new current_text
                current_text = current_text[end_pos:].lstrip()
                search_pos = 0
            else:
                search_pos = end_pos
                continue

        # Re-buffer whatever is left
        if completed_sentences:
            self._buffer = [current_text] if current_text else []

        return completed_sentences

    def flush(self) -> list[str]:
        """
        Flushes and returns any remaining text in the buffer as the final sentence.
        """
        if not self._buffer:
            return []

        remaining = "".join(self._buffer).strip()
        self._buffer.clear()

        # Clean trailing symbols or markdown if any
        remaining = re.sub(r'[\*\#\_]+', '', remaining).strip()
        return [remaining] if remaining else []

    def stream_sentences(self, token_stream: Iterable[str]) -> Generator[str, None, None]:
        """
        Takes an iterable/generator of tokens and yields complete sentences as they form.
        """
        for token in token_stream:
            for sentence in self.add_token(token):
                if sentence:
                    yield sentence

        for sentence in self.flush():
            if sentence:
                yield sentence
