from ragdemo.assembly import build_prompt, select_context
from ragdemo.core import Chunk, Hit
from ragdemo.retrievers import BM25Retriever
from ragdemo.retrievers.tokenizer import tokenize


def chunk(id: str, text: str) -> Chunk:
    return Chunk(id=id, doc_id=id, text=text)


def test_tokenizer_stems_and_drops_stopwords():
    assert tokenize("Returning the jackets") == ["return", "jacket"]


def test_tokenizer_keeps_codes_whole_and_split():
    assert tokenize("SKU TS-1042") == ["sku", "ts-1042", "ts", "1042"]


def test_bm25_ranks_matching_chunk_first():
    chunks = [
        chunk("a", "Linen shirts breathe in the heat."),
        chunk("b", "Waterproof jacket for heavy rain."),
        chunk("c", "Merino socks for hiking."),
    ]
    hits = BM25Retriever.build(chunks).retrieve("rain jackets", k=3)
    assert hits[0].chunk.id == "b"
    assert all(h.score > 0 and h.retriever == "bm25" for h in hits)


def test_bm25_returns_nothing_for_unknown_or_empty_queries():
    retriever = BM25Retriever.build([chunk("a", "Linen shirts.")])
    assert retriever.retrieve("zxqv", k=3) == []
    assert retriever.retrieve("what is the", k=3) == []


def test_context_budget_skips_long_hit_but_keeps_later_short_one():
    hits = [
        Hit(chunk("a", "one two three"), 3.0, "bm25"),
        Hit(chunk("b", "w " * 10), 2.0, "bm25"),
        Hit(chunk("c", "four five"), 1.0, "bm25"),
    ]
    assert [h.chunk.id for h in select_context(hits, max_words=6)] == ["a", "c"]


def test_prompt_unchanged_without_context():
    assert build_prompt("hi there", []) == "hi there"


def test_prompt_contains_numbered_sources_and_question():
    prompt = build_prompt("Q?", [Hit(chunk("doc#0", "Some fact."), 1.0, "bm25")])
    assert "[1] source: doc#0\nSome fact." in prompt
    assert prompt.endswith("### Question\n\nQ?")


def test_bm25_on_sample_corpus(pipeline):
    def bm25(query):
        return pipeline.run(query, only=["bm25"])

    assert bm25("how many days do I have to return an item?").hits[0].chunk.id.startswith(
        "text/returns_policy.md"
    )

    result = bm25("TS-1042")
    assert result.hits and all("TS-1042" in h.chunk.text for h in result.hits)

    result = bm25("supplier audit score")
    assert any(h.chunk.id.startswith("pdf/sustainability_report") for h in result.hits)

    result = bm25("hello, how are you?")
    assert result.hits == [] and result.prompt == "hello, how are you?"
