"""Gate and reranker behaviour on the sample corpus.

None of these prompts appear in config/gate_examples.yaml. Note that the two
thresholds (gate margin, reranker minimum score) were chosen by looking at
scores for prompts like these, so this is a regression check, not an
independent accuracy measurement.
"""

import pytest

DOMAIN = [
    "how long do I have to return an item?",
    "something warm for a rainy hike",
    "TS-1042",
    "is shipping free over a certain amount?",
    "which supplier had the worst audit result?",
    "what is the lead time for Nordvik Tekstil?",
    "can I tumble dry merino?",
    "does the Stormline shell have a good zip?",
    "student discount",
    "do you have a store in Lisbon?",
    "gift wrapping price",
]
OFF_TOPIC = [
    "hello, how are you?",
    "write me a poem about autumn",
    "what's 2+2?",
    "thanks, bye!",
    "who won the world cup in 2010?",
    "translate hello to French",
    "explain recursion",
    "what is the tallest mountain in the world?",
    "how do I bake sourdough bread?",
]


@pytest.mark.parametrize("prompt", DOMAIN)
def test_domain_prompts_get_context(pipeline, prompt):
    result = pipeline.run(prompt)
    assert result.gate.retrieve
    assert result.context and result.prompt != prompt


@pytest.mark.parametrize("prompt", OFF_TOPIC)
def test_off_topic_prompts_pass_through_unchanged(pipeline, prompt):
    assert pipeline.run(prompt).prompt == prompt


def test_gate_skips_small_talk_before_any_retrieval(pipeline):
    result = pipeline.run("hello, how are you?")
    assert result.gate.retrieve is False
    assert result.per_retriever == {} and result.reranked == 0


def test_reranker_catches_what_the_gate_lets_through(pipeline):
    # Not close to any gate example, so the gate retrieves; nothing found is relevant.
    result = pipeline.run("who won the world cup in 2010?")
    assert result.gate.retrieve is True
    assert result.reranked > 0 and result.hits == []


def test_reranker_fixes_the_fusion_ordering(pipeline):
    query = "something warm for a rainy hike"
    fused_only = [h.chunk.id for h in pipeline.run(query, rerank=False).hits]
    reranked = pipeline.run(query)
    assert "json/products.json:JK-4001#0" not in fused_only
    assert reranked.hits[0].chunk.id == "json/products.json:JK-4001#0"
    scores = [h.rerank_score for h in reranked.hits]
    assert scores == sorted(scores, reverse=True)


def test_stages_can_be_switched_off(pipeline):
    result = pipeline.run("hello, how are you?", gate=False, rerank=False)
    assert result.gate is None and result.reranked == 0
    assert result.hits and all(h.rerank_score is None for h in result.hits)
