"""Chunker interface, registry, and the helpers strategies share."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, ClassVar

from ragdemo.core.types import Chunk, Document

_REGISTRY: dict[str, type["Chunker"]] = {}


def register(cls: type["Chunker"]) -> type["Chunker"]:
    """Class decorator: makes a strategy selectable by its ``name`` in config."""
    if cls.name in _REGISTRY:
        raise ValueError(f"Chunker '{cls.name}' is already registered")
    _REGISTRY[cls.name] = cls
    return cls


def create_chunker(strategy: str, **params: Any) -> "Chunker":
    try:
        cls = _REGISTRY[strategy]
    except KeyError:
        raise ValueError(
            f"Unknown chunking strategy '{strategy}'. Available: {available_strategies()}"
        ) from None
    return cls(**params)


def available_strategies() -> list[str]:
    return sorted(_REGISTRY)


class Chunker(ABC):
    """A strategy only has to implement ``split``; ``chunk`` handles the rest."""

    name: ClassVar[str]

    @abstractmethod
    def split(self, text: str) -> list[str]:
        """Split raw text into chunk texts."""

    def chunk(self, doc: Document) -> list[Chunk]:
        pieces = [p for p in (s.strip() for s in self.split(doc.text)) if p]
        return [
            Chunk(
                id=f"{doc.id}#{i}",
                doc_id=doc.id,
                text=piece,
                metadata={
                    **doc.metadata,
                    "source": doc.source,
                    "format": doc.format,
                    "chunker": self.name,
                    "chunk_index": i,
                },
            )
            for i, piece in enumerate(pieces)
        ]


def word_count(text: str) -> int:
    return len(text.split())


def pack(
    pieces: list[str],
    size: int,
    overlap_from: Callable[[list[str]], list[str]],
    joiner: str = " ",
) -> list[str]:
    """Greedily merge consecutive pieces into chunks of at most ``size`` words.

    ``overlap_from`` receives the pieces of the chunk just closed and returns
    the trailing ones to repeat at the start of the next chunk. The overlap is
    dropped when it would push the next chunk over ``size``. A single piece
    larger than ``size`` becomes its own oversized chunk.
    """
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for piece in pieces:
        words = word_count(piece)
        if current and current_words + words > size:
            chunks.append(joiner.join(current))
            carried = overlap_from(current)
            carried_words = sum(word_count(c) for c in carried)
            if carried_words + words > size:
                carried, carried_words = [], 0
            current, current_words = list(carried), carried_words
        current.append(piece)
        current_words += words

    if current:
        chunks.append(joiner.join(current))
    return chunks
