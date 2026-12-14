"""The explorer's data: traces, the embedding map, the ingestion views, the server."""

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from ragdemo import explain
from ragdemo.retrievers.tokenizer import token_spans, tokenize
from ragdemo.web.server import make_handler


@pytest.fixture(scope="module")
def explainer(pipeline):
    return explain.Explainer(pipeline)


def test_token_spans_agree_with_tokenize():
    text = "Returning the TS-1042 jackets, please!"
    spans = token_spans(text)
    assert [t for _, _, tokens in spans for t in tokens] == tokenize(text)
    assert [text[a:b] for a, b, _ in spans] == ["Returning", "the", "TS-1042", "jackets", "please"]
    assert spans[1][2] == []  # stopword


def test_trace_matches_the_pipeline(pipeline, explainer):
    query = "which products use fabric from Norway?"
    trace = explainer.trace(query)
    assert trace["prompt"] == pipeline.run(query).prompt
    assert "".join(part["text"] for part in trace["parts"]) == trace["prompt"]
    assert [p["origin"] for p in trace["parts"] if p["kind"] == "context"] == [
        c["origin"] for c in trace["context"]
    ]
    assert trace["context"][0]["origin"] == "graph"
    assert {e["name"] for e in trace["entities"]} == {"Norway"}
    json.dumps(trace)  # everything must be serialisable


def test_trace_explains_each_stage(explainer):
    trace = explainer.trace("something warm for a rainy hike")
    assert len(trace["gate"]["neighbours"]["retrieve"]) == 3
    top = trace["retrievers"]["bm25"][0]
    assert top["spans"] and all(top["text"][a:b] for a, b in top["spans"])
    scored = [f for f in trace["fused"] if f["rerank_score"] is not None]
    assert len(scored) == trace["reranked"]
    kept = sorted((f for f in trace["fused"] if f["final_rank"]), key=lambda f: f["final_rank"])
    assert [f["final_rank"] for f in kept] == list(range(1, len(kept) + 1))
    assert all(f["rerank_score"] >= trace["settings"]["rerank_min_score"] for f in kept)
    assert len(trace["query_point"]) == 2


def test_trace_of_a_prompt_the_gate_stops(explainer):
    trace = explainer.trace("hello, how are you?")
    assert trace["stopped_by_gate"] and not trace["changed"]
    assert trace["retrievers"] == {} and trace["context"] == []
    assert trace["parts"] == [{"kind": "question", "text": "hello, how are you?", "origin": None}]


def test_sql_and_graph_facts_carry_what_the_viewer_draws(explainer):
    trace = explainer.trace("how many TS-1042 are in stock?")
    by_retriever = {f["retriever"]: f for f in trace["facts"]}
    assert by_retriever["sql"]["sql"]
    graph = by_retriever["graph"]["graph"]
    assert graph["centre"] == "product:TS-1042"
    keys = {n["key"] for n in graph["nodes"]}
    assert all(e["from"] in keys and e["to"] in keys for e in graph["edges"])


def test_embedding_map_has_one_point_per_chunk(pipeline, explainer):
    data = explainer.embedding_map()
    assert len(data["points"]) == len(pipeline.retrievers["vector"]._by_id)
    assert 0 < data["explained"] < 1


def test_ingestion_views(settings):
    files = explain.list_files(settings)
    assert {f["format"] for f in files["files"]} == {"text", "json", "csv", "pdf"}
    about = explain.describe_file(settings, "text/about.md")
    assert about["raw"].startswith("#") and about["total_documents"] == 1
    assert explain.describe_file(settings, "pdf/supplier_handbook.pdf")["raw"] is None

    doc = about["documents"][0]["id"]
    whole = explain.chunk_document(settings, doc, "record", 200, 0)["chunks"]
    assert len(whole) == 1 and whole[0]["overlap_words"] == 0
    fixed = explain.chunk_document(settings, doc, "fixed", 50, 10)["chunks"]
    assert len(fixed) > 2 and all(c["overlap_words"] == 10 for c in fixed[1:])
    with pytest.raises(KeyError):
        explain.chunk_document(settings, "nope", "fixed", 50, 0)


def test_server_answers_over_http(pipeline):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(pipeline))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/") as response:
            assert b"RAG pipeline explorer" in response.read()
        request = urllib.request.Request(
            base + "/api/trace",
            data=json.dumps({"prompt": "TS-1042", "only": ["bm25"]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request) as response:
            trace = json.loads(response.read())
        assert trace["changed"] and list(trace["retrievers"]) == ["bm25"]
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(base + "/api/file?path=missing.md")
        assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
