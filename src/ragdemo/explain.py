"""Everything the pipeline did for one prompt, as plain data.

``Pipeline.run`` returns the outcome; this module adds the "why" a viewer
needs: which words became which search tokens, which gate examples were
closest, which words of a chunk matched, where the prompt lands among the
chunk embeddings, what the reranker rejected. It only reads; it never changes
what the pipeline decides.

The same functions describe ingestion: a file as raw text, as Documents, and
as Chunks under any chunking strategy.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from ragdemo.assembly import prompt_parts
from ragdemo.chunking import available_strategies
from ragdemo.chunking.base import create_chunker, word_count
from ragdemo.chunking.headers import add_headers
from ragdemo.loaders import load_directory
from ragdemo.pipeline import Pipeline
from ragdemo.retrievers.tokenizer import token_spans

_PREVIEW_CHARS = 6000
_MAX_DOCUMENTS = 60


# -- query time ---------------------------------------------------------------


def _origin(hit) -> str:
    """Which retriever(s) a context item came from."""
    ranks = getattr(hit, "ranks", None)
    if ranks is None:
        return hit.retriever
    return "both" if len(ranks) > 1 else next(iter(ranks))


def _spans(text: str, terms: set[str]) -> list[list[int]]:
    return [[start, end] for start, end, tokens in token_spans(text) if terms & set(tokens)]


class Projection:
    """A fixed 2-D view of the chunk embeddings (PCA), so a prompt can be
    placed on the same map. Two dimensions keep only part of the picture:
    points that are close on the map are usually, not always, close in the
    full embedding space."""

    def __init__(self, ids: list[str], vectors: np.ndarray) -> None:
        self.ids = ids
        self._mean = vectors.mean(axis=0)
        _, singular, components = np.linalg.svd(vectors - self._mean, full_matrices=False)
        self._axes = components[:2]
        self.explained = float((singular[:2] ** 2).sum() / (singular**2).sum())
        self.points = self.project(vectors)

    def project(self, vectors: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(vectors) - self._mean) @ self._axes.T


class Explainer:
    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline
        self._projection: Projection | None = None

    # The map is computed once: it depends only on the index.
    @property
    def projection(self) -> Projection | None:
        vector = self.pipeline.retrievers.get("vector")
        if self._projection is None and vector is not None:
            self._projection = Projection(*vector.vectors())
        return self._projection

    def embedding_map(self) -> dict:
        projection = self.projection
        if projection is None:
            return {"points": [], "explained": 0.0}
        chunks = self.pipeline.retrievers["vector"]._by_id
        return {
            "explained": projection.explained,
            "points": [
                {
                    "id": chunk_id,
                    "x": float(x),
                    "y": float(y),
                    "format": chunks[chunk_id].metadata.get("format", ""),
                    "preview": " ".join(chunks[chunk_id].text.split())[:140],
                }
                for chunk_id, (x, y) in zip(projection.ids, projection.points)
            ],
        }

    def trace(self, query: str, **options) -> dict:
        p, s = self.pipeline, self.pipeline.settings
        result = p.run(query, **options)
        bm25 = p.retrievers.get("bm25")

        words = [
            {
                "word": query[start:end],
                "tokens": tokens,
                "known": [bool(bm25 and bm25.knows(t)) for t in tokens],
            }
            for start, end, tokens in token_spans(query)
        ]
        terms = {t for w in words for t, known in zip(w["tokens"], w["known"]) if known}

        gate = None
        if result.gate is not None:
            gate = {
                "retrieve": result.gate.retrieve,
                "retrieve_score": result.gate.retrieve_score,
                "skip_score": result.gate.skip_score,
                "margin": p.gate.margin,
                "overridden": result.gate_overridden,
                "neighbours": {
                    side: [{"text": text, "similarity": sim} for text, sim in examples]
                    for side, examples in p.gate.neighbours(query).items()
                },
            }

        retrievers = {
            name: [
                {
                    "id": hit.chunk.id,
                    "rank": rank,
                    "score": hit.score,
                    "format": hit.chunk.metadata.get("format", ""),
                    "text": hit.chunk.text,
                    "spans": _spans(hit.chunk.text, terms) if name == "bm25" else [],
                }
                for rank, hit in enumerate(hits, start=1)
            ]
            for name, hits in result.per_retriever.items()
        }

        final_rank = {hit.chunk.id: n for n, hit in enumerate(result.hits, start=1)}
        fused = [
            {
                "id": hit.chunk.id,
                "format": hit.chunk.metadata.get("format", ""),
                "fused_rank": hit.fused_rank,
                "fused_score": hit.score,
                "ranks": hit.ranks,
                "rerank_score": hit.rerank_score,
                "final_rank": final_rank.get(hit.chunk.id),
                "text": hit.chunk.text,
            }
            for hit in result.fused
        ]

        in_context = {hit.chunk.id for hit in result.context}
        graph = p.retrievers.get("graph")
        facts = []
        for fact in result.facts:
            entity = fact.chunk.metadata.get("entity")
            drawable = fact.retriever == "graph" and entity and "path/" not in fact.chunk.id
            facts.append({
                "id": fact.chunk.id,
                "retriever": fact.retriever,
                "text": fact.chunk.text,
                "sql": fact.chunk.metadata.get("sql", []),
                "graph": graph.neighbourhood(entity) if drawable else None,
                "in_context": fact.chunk.id in in_context,
            })

        context = [
            {
                "n": n,
                "id": hit.chunk.id,
                "origin": _origin(hit),
                "words": word_count(hit.chunk.text),
                "text": hit.chunk.text,
            }
            for n, hit in enumerate(result.context, start=1)
        ]
        over_budget = [
            hit.chunk.id for hit in result.facts + result.hits if hit.chunk.id not in in_context
        ]
        removed = []
        for item in result.removed:
            text = item.hit.chunk.text
            at = text.find(item.detail) if item.reason == "injection" else -1
            removed.append({
                "id": item.hit.chunk.id,
                "reason": item.reason,
                "detail": item.detail,
                "overlap": item.overlap,
                "text": text,
                "spans": [[at, at + len(item.detail)]] if at >= 0 else [],
            })

        origins = iter(c["origin"] for c in context)
        parts = [
            {"kind": kind, "text": text, "origin": next(origins) if kind == "context" else None}
            for kind, text in prompt_parts(query, result.context)
        ]

        point = None
        if "vector" in result.per_retriever and self.projection is not None:
            vector = p.retrievers["vector"].embed_query(query)
            point = [float(v) for v in self.projection.project(vector)[0]]

        return {
            "query": query,
            "prompt": result.prompt,
            "changed": result.prompt != query,
            "stopped_by_gate": bool(gate and not gate["retrieve"] and not gate["overridden"]),
            "settings": {
                "top_k": options.get("k") or s.top_k,
                "candidates": s.candidates,
                "rrf_k": s.rrf_k,
                "max_words": s.max_context_words,
                "rerank_model": s.rerank_model,
                "rerank_min_score": s.rerank_min_score,
                "rerank_candidates": s.rerank_candidates,
                "diversity_threshold": s.diversity_threshold,
                "embedding_model": s.embedding_model,
                "index_id": s.index_id,
            },
            "words": words,
            "entities": [
                {"type": e.type, "id": e.id, "name": e.name} for e in result.route.entities
            ],
            "route": {
                "text": result.route.text,
                "structured": result.route.structured,
                "skipped": result.route.skipped,
            },
            "gate": gate,
            "retrievers": retrievers,
            "fused": fused,
            "reranked": result.reranked,
            "facts": facts,
            "context": context,
            "over_budget": over_budget,
            "removed": removed,
            "excluded": list(result.excluded),
            "audience": options.get("audience") or s.audience,
            "timings": {stage: seconds * 1000 for stage, seconds in result.timings.items()},
            "parts": parts,
            "query_point": point,
        }


# -- ingestion ----------------------------------------------------------------


@lru_cache(maxsize=4)
def _documents(data_dir: Path) -> dict[str, list]:
    """Documents grouped by the file they came from (path relative to data_dir)."""
    by_file: dict[str, list] = {}
    for doc in load_directory(data_dir):
        relative = Path(doc.source).relative_to(data_dir).as_posix()
        by_file.setdefault(relative, []).append(doc)
    return by_file


def list_files(settings) -> dict:
    files = []
    for path, docs in _documents(settings.data_dir).items():
        spec = settings.chunking.spec_for(docs[0].format)
        files.append({
            "path": path,
            "format": docs[0].format,
            "documents": len(docs),
            "bytes": (settings.data_dir / path).stat().st_size,
            "chunking": spec,
        })
    return {"files": files, "strategies": available_strategies()}


def describe_file(settings, path: str) -> dict:
    docs = _documents(settings.data_dir).get(path)
    if docs is None:
        raise KeyError(path)
    fmt = docs[0].format
    raw = None  # a PDF is binary; there is nothing readable to show before loading
    if fmt != "pdf":
        raw = (settings.data_dir / path).read_text(encoding="utf-8")[:_PREVIEW_CHARS]
    return {
        "path": path,
        "format": fmt,
        "raw": raw,
        "total_documents": len(docs),
        "documents": [
            {
                "id": doc.id,
                "words": word_count(doc.text),
                "text": doc.text,
                "metadata": {k: v for k, v in doc.metadata.items() if k != "text"},
            }
            for doc in docs[:_MAX_DOCUMENTS]
        ],
    }


def _shared_words(previous: list[str], current: list[str]) -> int:
    """How many words at the start of ``current`` repeat the end of ``previous``."""
    for n in range(min(len(previous), len(current)), 0, -1):
        if previous[-n:] == current[:n]:
            return n
    return 0


def chunk_document(settings, doc_id: str, strategy: str, size: int, overlap: int) -> dict:
    doc = next(
        (d for docs in _documents(settings.data_dir).values() for d in docs if d.id == doc_id),
        None,
    )
    if doc is None:
        raise KeyError(doc_id)
    params = {
        "record": {},
        "sentence": {"size": size, "overlap_sentences": overlap},
    }.get(strategy, {"size": size, "overlap": overlap})
    chunks = create_chunker(strategy, **params).chunk(doc)
    headers = [""] * len(chunks)
    if settings.headers_enabled:
        everything = [d for docs in _documents(settings.data_dir).values() for d in docs]
        headers = [c.metadata.get("header", "") for c in add_headers(chunks, everything)]
    out = []
    previous: list[str] = []
    for chunk, header in zip(chunks, headers):
        words = chunk.text.split()
        out.append({
            "id": chunk.id,
            "words": len(words),
            "header": header,  # the line added in front of the chunk, if any
            "text": chunk.text,
            "overlap_words": _shared_words(previous, words),
        })
        previous = words
    return {"doc_id": doc_id, "strategy": strategy, "params": params, "chunks": out}
