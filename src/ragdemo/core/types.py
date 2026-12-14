"""Data shapes shared by every pipeline stage.

Loaders turn files into Documents, chunkers turn Documents into Chunks, and
every index and retriever works on Chunks only. Nothing downstream of the
loaders knows which file format a piece of text came from, except through
``format`` and ``metadata``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    """One loadable unit: a text file, a PDF page, a CSV row, a JSON object."""

    id: str
    text: str
    source: str
    format: str  # "text" | "json" | "csv" | "pdf"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """The unit that gets indexed and retrieved."""

    id: str
    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


    @property
    def file(self) -> str:
        """The file this chunk comes from, relative to the data directory."""
        return self.doc_id.split(":")[0]


@dataclass(frozen=True)
class Hit:
    """One retrieved chunk. Scores are only comparable within one retriever."""

    chunk: Chunk
    score: float
    retriever: str
