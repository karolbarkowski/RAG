"""Dense retrieval: embeddings stored in a local Chroma vector database."""

from __future__ import annotations

from pathlib import Path

from ragdemo.core.types import Chunk, Hit
from ragdemo.embeddings import Embedder
from ragdemo.retrievers.base import Retriever

_COLLECTION = "chunks"
_BATCH = 2000  # stay well under Chroma's per-call limit


def _client(directory: Path):
    import chromadb  # slow import, keep lazy
    from chromadb.config import Settings as ChromaSettings

    return chromadb.PersistentClient(
        path=str(directory), settings=ChromaSettings(anonymized_telemetry=False)
    )


class VectorRetriever(Retriever):
    name = "vector"

    def __init__(self, chunks, collection, embedder: Embedder, min_similarity: float) -> None:
        self._by_id = {c.id: c for c in chunks}
        self._collection = collection
        self._embedder = embedder
        self._min_similarity = min_similarity

    @staticmethod
    def _embedder_for(settings) -> Embedder:
        return Embedder(settings.embedding_model, settings.query_prefix)

    @classmethod
    def create(cls, chunks, directory: Path, settings) -> "VectorRetriever":
        embedder = cls._embedder_for(settings)
        vectors = embedder.embed_documents([c.text for c in chunks])
        collection = _client(directory).create_collection(
            _COLLECTION,
            embedding_function=None,  # we supply the vectors ourselves
            configuration={"hnsw": {"space": "cosine"}},
        )
        for start in range(0, len(chunks), _BATCH):
            batch = chunks[start : start + _BATCH]
            collection.add(
                ids=[c.id for c in batch],
                embeddings=vectors[start : start + _BATCH],
                metadatas=[
                    {"format": c.metadata.get("format", ""), "file": c.file} for c in batch
                ],
            )
        return cls(chunks, collection, embedder, settings.min_similarity)

    @classmethod
    def load(cls, directory: Path, chunks, settings) -> "VectorRetriever":
        collection = _client(directory).get_collection(_COLLECTION, embedding_function=None)
        return cls(chunks, collection, cls._embedder_for(settings), settings.min_similarity)

    def vectors(self) -> tuple[list[str], "np.ndarray"]:
        """Every stored chunk id with its embedding, for inspection and plots."""
        import numpy as np

        stored = self._collection.get(include=["embeddings"])
        return list(stored["ids"]), np.asarray(stored["embeddings"], dtype=float)

    def embed_query(self, query: str) -> "np.ndarray":
        return self._embedder.embed_query(query)

    def retrieve(self, query: str, k: int, exclude: tuple[str, ...] = ()) -> list[Hit]:
        if not query.strip() or not self._by_id:
            return []
        result = self._collection.query(
            query_embeddings=[self._embedder.embed_query(query)],
            n_results=min(k, len(self._by_id)),
            include=["distances"],
            # A metadata filter: the database skips these chunks while searching.
            where={"file": {"$nin": list(exclude)}} if exclude else None,
        )
        hits = []
        for chunk_id, distance in zip(result["ids"][0], result["distances"][0]):
            similarity = 1.0 - distance  # Chroma reports cosine distance
            if similarity >= self._min_similarity:
                hits.append(Hit(self._by_id[chunk_id], similarity, self.name))
        return hits
