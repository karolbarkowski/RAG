"""Sparse keyword retrieval with BM25."""

from __future__ import annotations

from pathlib import Path

import bm25s
import numpy as np

from ragdemo.core.types import Chunk, Hit
from ragdemo.retrievers.base import Retriever
from ragdemo.retrievers.tokenizer import tokenize


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, chunks: list[Chunk], model: bm25s.BM25) -> None:
        self._chunks = chunks
        self._model = model

    @classmethod
    def build(cls, chunks: list[Chunk]) -> "BM25Retriever":
        """In-memory index, not persisted."""
        model = bm25s.BM25()
        model.index([tokenize(c.text) for c in chunks], show_progress=False)
        return cls(chunks, model)

    @classmethod
    def create(cls, chunks, directory: Path, settings=None) -> "BM25Retriever":
        retriever = cls.build(chunks)
        retriever._model.save(str(directory), show_progress=False)
        return retriever

    @classmethod
    def load(cls, directory: Path, chunks, settings=None) -> "BM25Retriever":
        return cls(chunks, bm25s.BM25.load(str(directory), show_progress=False))

    def knows(self, token: str) -> bool:
        """Does this token occur anywhere in the indexed corpus?"""
        return token in self._model.vocab_dict

    def retrieve(self, query: str, k: int, exclude: tuple[str, ...] = ()) -> list[Hit]:
        # Words the corpus has never seen cannot match anything.
        tokens = [t for t in tokenize(query) if t in self._model.vocab_dict]
        if not tokens or not self._chunks:
            return []
        # 1 = may be returned, 0 = excluded. Excluded chunks score zero.
        mask = (
            np.array([c.file not in exclude for c in self._chunks], dtype=np.float32)
            if exclude else None
        )
        indices, scores = self._model.retrieve(
            [tokens], k=min(k, len(self._chunks)), show_progress=False, weight_mask=mask
        )
        return [
            Hit(self._chunks[int(i)], float(s), self.name)
            for i, s in zip(indices[0], scores[0])
            if s > 0
        ]
