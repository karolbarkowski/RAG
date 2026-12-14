"""Merge ranked lists from different retrievers with Reciprocal Rank Fusion.

BM25 scores and cosine similarities live on different scales, so they cannot
be added or compared. RRF ignores the scores and uses only each chunk's rank:

    fused score = sum over retrievers of 1 / (k + rank)

A chunk found by several retrievers, or ranked near the top of one, wins.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ragdemo.core.types import Chunk, Hit


@dataclass
class FusedHit:
    chunk: Chunk
    score: float = 0.0
    ranks: dict[str, int] = field(default_factory=dict)  # retriever name -> 1-based rank
    fused_rank: int = 0  # 1-based position after fusion
    rerank_score: float | None = None  # set when the reranker has scored this chunk


def reciprocal_rank_fusion(ranked_lists: dict[str, list[Hit]], k: int = 60) -> list[FusedHit]:
    fused: dict[str, FusedHit] = {}
    for retriever, hits in ranked_lists.items():
        for rank, hit in enumerate(hits, start=1):
            entry = fused.setdefault(hit.chunk.id, FusedHit(hit.chunk))
            entry.score += 1.0 / (k + rank)
            entry.ranks[retriever] = rank
    # Ties are broken by chunk id so the order is stable between runs.
    ordered = sorted(fused.values(), key=lambda f: (-f.score, f.chunk.id))
    for position, hit in enumerate(ordered, start=1):
        hit.fused_rank = position
    return ordered
