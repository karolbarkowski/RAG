"""Built-in chunking strategies. All sizes are in whitespace-separated words.

To add a strategy: subclass Chunker, set ``name``, implement ``split``, and
decorate with ``@register``. It is then usable from config by that name.
"""

from __future__ import annotations

import re

from ragdemo.chunking.base import Chunker, pack, register, word_count

_SENTENCE_END = r"(?<=[.!?])\s+"


@register
class RecordChunker(Chunker):
    """The whole document is one chunk. For CSV rows and JSON objects."""

    name = "record"

    def split(self, text: str) -> list[str]:
        return [text]


@register
class FixedChunker(Chunker):
    """Sliding window of ``size`` words, ignoring sentence boundaries.

    The naive baseline: useful mainly to show what the other strategies fix.
    """

    name = "fixed"

    def __init__(self, size: int = 200, overlap: int = 0) -> None:
        if not 0 <= overlap < size:
            raise ValueError("overlap must be >= 0 and smaller than size")
        self.size = size
        self.overlap = overlap

    def split(self, text: str) -> list[str]:
        words = text.split()
        step = self.size - self.overlap
        return [
            " ".join(words[start : start + self.size])
            for start in range(0, len(words), step)
            if start == 0 or start + self.overlap < len(words)
        ]


@register
class SentenceChunker(Chunker):
    """Packs whole sentences up to ``size`` words; never cuts mid-sentence."""

    name = "sentence"

    def __init__(self, size: int = 200, overlap_sentences: int = 0) -> None:
        if overlap_sentences < 0:
            raise ValueError("overlap_sentences must be >= 0")
        self.size = size
        self.overlap_sentences = overlap_sentences

    def split(self, text: str) -> list[str]:
        sentences = [s for s in re.split(_SENTENCE_END, text.strip()) if s.strip()]
        n = self.overlap_sentences
        return pack(sentences, self.size, lambda closed: closed[-n:] if n else [])


@register
class RecursiveChunker(Chunker):
    """Splits on the coarsest boundary that works: paragraph, line, sentence, word.

    Text that already fits stays whole, so paragraphs survive intact when they
    can, and only oversized ones are broken down further.
    """

    name = "recursive"

    _SEPARATORS = (r"\n\s*\n", r"\n", _SENTENCE_END, r"\s+")

    def __init__(self, size: int = 200, overlap: int = 0) -> None:
        if not 0 <= overlap < size:
            raise ValueError("overlap must be >= 0 and smaller than size")
        self.size = size
        self.overlap = overlap

    def split(self, text: str) -> list[str]:
        pieces = self._break_down(text, self._SEPARATORS)
        return pack(pieces, self.size, self._trailing_overlap)

    def _break_down(self, text: str, separators: tuple[str, ...]) -> list[str]:
        if word_count(text) <= self.size or not separators:
            return [text.strip()] if text.strip() else []
        parts = [p for p in re.split(separators[0], text) if p.strip()]
        out: list[str] = []
        for part in parts:
            out.extend(self._break_down(part, separators[1:]))
        return out

    def _trailing_overlap(self, closed: list[str]) -> list[str]:
        carried: list[str] = []
        words = 0
        for piece in reversed(closed):
            words += word_count(piece)
            if words > self.overlap:
                break
            carried.insert(0, piece)
        return carried
