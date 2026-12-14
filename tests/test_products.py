"""Product search: the intent rules, the SQL they produce, and the whole search."""

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from ragdemo.catalog import load_catalog
from ragdemo.products.intent import IntentParser
from ragdemo.products.search import ProductSearch, build_query
from ragdemo.products.trace import ProductExplainer
from ragdemo.web.server import make_handler

DATA = Path(__file__).parent.parent / "data" / "raw"


@pytest.fixture(scope="module")
def parser():
    return IntentParser(load_catalog(DATA))


@pytest.fixture(scope="module")
def search(settings):
    return ProductSearch(settings)


def labels(intent):
    return [c.label for c in intent.constraints]


# -- intent -------------------------------------------------------------------


def test_requirements_and_meaning_are_separated(parser):
    intent = parser.parse("a warm navy jacket under €150 for a rainy hike")
    assert labels(intent) == ["warmth ≥ 3 (scale 0–5)", "colour: navy", "category: Jackets", "price < €150"]
    assert intent.constraints[0].vague
    assert intent.semantic == "for a rainy hike"


@pytest.mark.parametrize("prompt, expected", [
    ("jeans between 50 and 100 euros", "price €50–€100"),
    ("socks under 20", "price < €20"),
    ("a shirt up to €60", "price ≤ €60"),
    ("a jacket over 200 euros", "price > €200"),
    ("trousers around 80 euros", "price €64–€96"),
    ("a €40 tee", "price ≤ €40"),
    ("something cheap", "price ≤ €50"),
])
def test_prices(parser, prompt, expected):
    assert expected in labels(parser.parse(prompt))


def test_numbers_that_are_not_prices_are_left_alone(parser):
    intent = parser.parse("fabric from 2020")
    assert not any(c.field == "price" for c in intent.constraints)


def test_everyday_words_map_to_catalog_values(parser):
    intent = parser.parse("blue jumper in wool")
    by_field = {c.field: c.value for c in intent.constraints}
    assert "navy" in by_field["colour"] and "indigo" in by_field["colour"]
    assert by_field["category"] == ("Knitwear",)
    assert set(by_field["material"]) == {"merino wool", "lambswool", "cashmere"}


def test_longest_phrase_wins(parser):
    intent = parser.parse("light blue shirt")
    assert labels(intent) == ["colour: light blue", "category: Shirts"]
    assert parser.parse("a t-shirt").constraints[0].value == ("T-Shirts",)


def test_negation_excludes(parser):
    intent = parser.parse("waterproof jacket, not black, without wool")
    assert "colour: not black, washed black" in labels(intent)
    assert any(c.field == "material" and c.op == "not in" for c in intent.constraints)
    assert parser.parse("not waterproof").constraints[0].value == (False,)


def test_narrow_words_stay_in_the_text(parser):
    intent = parser.parse("Tundra parka")
    assert intent.constraints[0].keep and intent.semantic == "Tundra parka"


def test_ambiguous_colours_need_context(parser):
    assert not parser.parse("for a walk in the forest").constraints
    assert labels(parser.parse("a dress in forest")) == ["category: Dresses", "colour: forest"]


def test_superlatives_sort(parser):
    intent = parser.parse("cheapest merino in stock")
    assert intent.sort.field == "price_eur" and not intent.sort.descending
    assert labels(intent) == ["material: merino wool", "in stock"]
    assert intent.semantic == ""


def test_sizes_and_product_codes(parser):
    assert "size: M" in labels(parser.parse("blue shirts in size M"))
    assert "size: 32" in labels(parser.parse("jeans, waist 32"))
    assert labels(parser.parse("TS-1042")) == ["product: TS-1042"]
    assert not parser.parse("XY-9999").constraints


# -- SQL ----------------------------------------------------------------------


def test_query_uses_parameters_and_one_exists_per_item(parser, search):
    intent = parser.parse("white shirt in size M in stock under €70")
    query = build_query(intent.constraints, intent.sort)
    assert "'white'" not in query.sql and "'white'" in query.display
    assert query.sql.count("EXISTS") == 1  # colour, size and stock on the same SKU
    rows = search.conn.execute(query.sql, query.params).fetchall()
    assert [r[0] for r in rows] == ["SH-2010", "SH-2015"]


def test_stock_filter_reads_the_inventory(search):
    result = search.run("cheapest merino in stock", vector=False)
    assert [p.product["id"] for p in result.picks] == ["AC-7001", "KN-3005", "KN-3001", "DR-6005"]
    assert all(v["stock"] > 0 for p in result.picks for v in p.variants)


# -- the whole search ----------------------------------------------------------


def test_filters_keep_out_what_meaning_would_pick(search):
    without = search.run("a jacket under €150 for a rainy hike", filters=False)
    assert without.picks[0].product["id"] == "JK-4001"  # €189: meaning alone ignores the price
    with_filters = search.run("a jacket under €150 for a rainy hike")
    assert all(p.product["price_eur"] < 150 for p in with_filters.picks)
    assert {p.product["category"] for p in with_filters.picks} == {"Jackets"}


def test_relaxing_gives_up_only_what_it_must(search):
    result = search.run("a warm navy jacket under €150 for a rainy hike")
    assert [c.label for c in result.dropped] == ["colour: navy"]
    assert [p.product["id"] for p in result.picks] == ["JK-4010"]
    assert "not applied: colour: navy" in result.prompt
    assert search.run("a warm navy jacket under €150", relax=False).picks == []


def test_off_topic_prompts_pass_through(search):
    for prompt in ["what are your shipping costs?", "who won the world cup in 2010?", "hello, how are you?"]:
        result = search.run(prompt)
        assert not result.changed and result.prompt == prompt


def test_trace_is_plain_data(search):
    trace = ProductExplainer(search).trace("blue shirts in size M")
    json.dumps(trace)
    assert trace["sql"]["rows"] and not trace["vector"]["ran"]
    assert all(p["variants"] for p in trace["combine"]["picks"])


def test_server_serves_the_product_page(pipeline):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(pipeline))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/products") as response:
            assert b"Product search explorer" in response.read()
        request = urllib.request.Request(
            base + "/api/products", data=json.dumps({"prompt": "jeans under 100"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request) as response:
            trace = json.loads(response.read())
        assert trace["changed"] and trace["combine"]["picks"][0]["id"] == "TR-5001"
    finally:
        server.shutdown()
        server.server_close()
