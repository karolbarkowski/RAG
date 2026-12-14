"""Entity linking, the knowledge graph, SQL templates and the router."""

import sqlite3

import pytest

from ragdemo.entities import linker_for


@pytest.fixture(scope="module")
def link(settings):
    linker = linker_for(settings.data_dir)
    return lambda text: {e.key for e in linker.link(text)}


# -- entity linking -------------------------------------------------------


@pytest.mark.parametrize(
    "prompt, expected",
    [
        ("TS-1042", {"product:TS-1042"}),
        ("is sku ts-1042-whi-xs back soon?", {"product:TS-1042"}),
        ("does the Stormline shell have a good zip?", {"product:JK-4001"}),
        ("Fjord merino socks", {"product:AC-7001"}),  # not the Fjord base layer
        ("compare the Stormline shell and the Tundra parka", {"product:JK-4001", "product:JK-4005"}),
        ("lead time for Nordvik Tekstil", {"supplier:SUP-03"}),
        ("tell me about Anatolia Denim", {"supplier:SUP-04"}),  # not the jeans, not denim
        ("best selling jackets in Germany", {"category:Jackets", "country:Germany"}),
        ("can I tumble dry merino?", {"material:merino wool"}),
        ("where is my order ORD-10017?", {"order:ORD-10017"}),
    ],
)
def test_linker_finds_entities(link, prompt, expected):
    assert link(prompt) == expected


@pytest.mark.parametrize(
    "prompt",
    ["something warm for a rainy hike", "hello, how are you?", "ZZ-9999", "Anatolia", "Fjord merino"],  # the last two fit two names equally well
)
def test_linker_does_not_guess(link, prompt):
    assert not any(key.startswith(("product:", "supplier:")) for key in link(prompt))


# -- knowledge graph ------------------------------------------------------


def facts(pipeline, name, prompt):
    return {h.chunk.id: h.chunk.text for h in pipeline.retrievers[name].retrieve(prompt, 10)}


def test_graph_answers_a_two_hop_question(pipeline):
    # country -> supplier -> products: no single record holds this answer.
    found = facts(pipeline, "graph", "which products use fabric from Norway?")
    text = found["graph:country/Norway"]
    assert "Nordvik Tekstil" in text
    assert "Stormline Rain Shell" in text and "Tundra Insulated Parka" in text
    assert "Harbour Organic Tee" not in text


def test_graph_describes_a_product_with_its_supply_chain(pipeline):
    text = facts(pipeline, "graph", "what goes well with the Stormline shell?")["graph:product/JK-4001"]
    assert "Fjord Merino Base Layer (KN-3005)" in text
    assert "recycled polyester, supplied by Nordvik Tekstil (SUP-03), Norway" in text


def test_graph_connects_two_entities(pipeline):
    found = facts(pipeline, "graph", "is the Minho Linen Shirt made in Portugal?")
    path = found["graph:path/SH-2010/Portugal"]
    assert "gets material from Tecidos Minho" in path and "is located in Portugal" in path


def test_graph_ignores_a_group_mentioned_in_passing(pipeline):
    assert facts(pipeline, "graph", "do you ship to Norway?") == {}
    assert facts(pipeline, "graph", "how should I dress for an interview?") == {}


# -- SQL ------------------------------------------------------------------


def test_sql_stock_matches_the_inventory_file(pipeline, settings):
    from ragdemo.catalog import load_catalog

    rows = [r for r in load_catalog(settings.data_dir).inventory if r["product_id"] == "TS-1042"]
    text = facts(pipeline, "sql", "how many TS-1042 are in stock?")["sql:product_stock/TS-1042"]
    assert f"{sum(r['stock'] for r in rows)} units in total" in text
    assert text.count("\n- ") == len(rows)


def test_sql_best_sellers_respects_filters(pipeline):
    everything = facts(pipeline, "sql", "what are your best sellers?")["sql:best_sellers/all"]
    jackets = facts(pipeline, "sql", "best selling jackets in Germany")["sql:best_sellers/all"]
    assert everything.count("\n- ") == 5
    assert "(Jackets, Germany)" in jackets
    assert all("(JK-" in line for line in jackets.splitlines()[1:])


def test_sql_order_lookup_and_rating(pipeline):
    assert "status:" in facts(pipeline, "sql", "where is my order ORD-10017?")["sql:order_status/ORD-10017"]
    rating = facts(pipeline, "sql", "how is the Alpine Merino Crew rated?")
    assert "out of 5" in rating["sql:product_rating/KN-3001"]


def test_sql_has_no_answer_outside_its_templates(pipeline):
    assert facts(pipeline, "sql", "what is the average order value per loyalty tier?") == {}
    assert facts(pipeline, "sql", "how long do I have to return an item?") == {}


def test_sql_database_is_read_only(pipeline):
    with pytest.raises(sqlite3.OperationalError):
        pipeline.retrievers["sql"]._conn.execute("DELETE FROM orders")


# -- router and pipeline --------------------------------------------------


def test_router_runs_structured_retrievers_only_when_needed(pipeline):
    plain = pipeline.run("how long do I have to return an item?")
    assert plain.route.structured == {} and plain.facts == []
    assert set(plain.route.skipped) == {"graph", "sql"}

    stock = pipeline.run("how many TS-1042 are in stock?")
    assert set(stock.route.structured) == {"graph", "sql"}
    assert set(stock.route.text) == {"bm25", "vector"}


def test_facts_come_first_in_the_prompt(pipeline):
    result = pipeline.run("how many TS-1042 are in stock?")
    assert [h.chunk.id for h in result.context[:2]] == [
        "graph:product/TS-1042", "sql:product_stock/TS-1042",
    ]
    assert result.prompt.index("[1] source: graph:product/TS-1042") < result.prompt.index("[3]")


def test_bare_product_code_now_brings_the_catalog_entry(pipeline):
    result = pipeline.run("TS-1042")
    assert "Harbour Organic Tee" in result.prompt and "organic cotton" in result.prompt


def test_named_entity_overrides_the_gate(pipeline):
    # Phrased as small talk, so the gate would skip it, but it names a product.
    result = pipeline.run("hey, what's up with JK-4001?")
    assert result.facts and "Stormline Rain Shell" in result.prompt
    if not result.gate.retrieve:
        assert result.gate_overridden


def test_only_can_select_a_structured_retriever(pipeline):
    result = pipeline.run("which products use fabric from Norway?", only=["graph"])
    assert result.per_retriever == {} and result.hits == []
    assert [h.chunk.id for h in result.context] == ["graph:country/Norway"]
