"""Common interface for every retrieval method (BM25, vector, graph, SQL)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from ragdemo.core.types import Chunk, Hit

if TYPE_CHECKING:
    from ragdemo.settings import Settings


class Retriever(ABC):
    name: ClassVar[str]
    # Text retrievers rank chunks of the corpus. Structured retrievers (graph,
    # SQL) compute facts from records instead; see StructuredRetriever.
    structured: ClassVar[bool] = False

    @classmethod
    @abstractmethod
    def create(cls, chunks: list[Chunk], directory: Path, settings: "Settings") -> "Retriever":
        """Build the index from scratch and persist it in ``directory``."""

    @classmethod
    @abstractmethod
    def load(cls, directory: Path, chunks: list[Chunk], settings: "Settings") -> "Retriever":
        """Open an index previously written by ``create``."""

    @abstractmethod
    def retrieve(self, query: str, k: int, exclude: tuple[str, ...] = ()) -> list[Hit]:
        """Best ``k`` chunks for ``query``, best first. May return fewer, or none.

        ``exclude`` lists files (as in ``Chunk.file``) whose chunks must not be
        returned. The filter is applied inside the search, so the caller still
        gets ``k`` results from what remains.
        """


class StructuredRetriever(Retriever):
    """A retriever that answers from records rather than from text.

    Its results are facts computed for the entities a prompt names (a
    product's suppliers, its stock level). They are not candidates to be
    ranked against text chunks: when a structured retriever has something to
    say, the answer is exact, so the pipeline puts it into the context
    directly, ahead of whatever text search finds.
    """

    structured = True

    def __init__(self, settings: "Settings") -> None:
        from ragdemo.entities import linker_for

        self._linker = linker_for(settings.data_dir)

    @abstractmethod
    def match(self, query: str, entities: list, exclude: tuple[str, ...] = ()) -> str | None:
        """Why this retriever can answer ``query``, or None if it cannot."""

    @abstractmethod
    def facts(self, query: str, entities: list, exclude: tuple[str, ...] = ()) -> list[Hit]:
        """The facts for ``query``, given the entities already linked in it."""

    def retrieve(self, query: str, k: int, exclude: tuple[str, ...] = ()) -> list[Hit]:
        return self.facts(query, self._linker.link(query), exclude)[:k]

    def fact(self, key: str, text: str, **metadata) -> Hit:
        chunk_id = f"{self.name}:{key}"
        metadata = {"source": self.name, "format": self.name, **metadata}
        return Hit(Chunk(chunk_id, chunk_id, text, metadata), 1.0, self.name)
