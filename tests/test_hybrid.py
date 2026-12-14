import pytest

from ragdemo.core import Chunk, Hit
from ragdemo.fusion import reciprocal_rank_fusion
from ragdemo.indexing import load_indexes


def hits(retriever: str, *ids: str) -> list[Hit]:
    return [Hit(Chunk(id=i, doc_id=i, text=i), 1.0, retriever) for i in ids]


def test_rrf_rewards_chunks_found_by_both_retrievers():
    fused = reciprocal_rank_fusion(
        {"bm25": hits("bm25", "a", "b", "c"), "vector": hits("vector", "d", "b", "e")}, k=60
    )
    assert fused[0].chunk.id == "b"
    assert fused[0].ranks == {"bm25": 2, "vector": 2}
    assert fused[0].score == pytest.approx(2 / 62)
    # Single-list chunks follow, ordered by rank, ties broken by id.
    assert [f.chunk.id for f in fused[1:]] == ["a", "d", "c", "e"]


def test_rrf_ignores_raw_scores():
    low = [Hit(Chunk("x", "x", "x"), 0.001, "vector"), Hit(Chunk("y", "y", "y"), 0.0001, "vector")]
    high = [Hit(Chunk("y", "y", "y"), 99.0, "bm25"), Hit(Chunk("x", "x", "x"), 98.0, "bm25")]
    fused = reciprocal_rank_fusion({"vector": low, "bm25": high})
    assert fused[0].score == pytest.approx(fused[1].score)


def test_rrf_with_empty_lists():
    assert reciprocal_rank_fusion({"bm25": [], "vector": []}) == []


def test_indexes_round_trip_through_disk(pipeline, settings):
    _, loaded = load_indexes(settings)
    for retriever in loaded:
        original = pipeline.retrievers[retriever.name]
        query = "free shipping threshold"
        assert [h.chunk.id for h in retriever.retrieve(query, 5)] == [
            h.chunk.id for h in original.retrieve(query, 5)
        ]


def test_vector_finds_meaning_where_bm25_finds_only_words(pipeline):
    query = "something warm for a rainy hike"
    raw = dict(gate=False, rerank=False, diversity=False)  # the retrievers themselves
    vector = [h.chunk.id for h in pipeline.run(query, only=["vector"], **raw).hits]
    bm25 = [h.chunk.id for h in pipeline.run(query, only=["bm25"], **raw).hits]
    # The rain shell never uses the words "rainy" or "hike".
    assert "json/products.json:JK-4001#0" in vector
    assert "json/products.json:JK-4001#0" not in bm25


def test_vector_scores_are_cosine_similarities(pipeline):
    scores = [h.score for h in pipeline.run("linen shirt", only=["vector"]).per_retriever["vector"]]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0 <= s <= 1.0 for s in scores)


def test_hybrid_agrees_on_clear_questions(pipeline):
    result = pipeline.run("how many days do I have to return an item?")
    assert set(result.per_retriever) == {"bm25", "vector"}
    top = result.hits[0]
    assert top.chunk.id.startswith("text/returns_policy.md")
    assert top.ranks["bm25"] <= 2 and top.ranks["vector"] <= 2
    assert top.rerank_score > 0
    assert "30 days" in result.prompt


def test_hybrid_keeps_exact_code_matches_on_top(pipeline):
    assert "TS-1042" in pipeline.run("TS-1042").hits[0].chunk.text


def test_unknown_retriever_name_rejected(pipeline):
    with pytest.raises(ValueError, match="bm25"):
        pipeline.run("x", only=["elastic"])
