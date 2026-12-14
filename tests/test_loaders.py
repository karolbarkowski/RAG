import json
from collections import Counter
from pathlib import Path

import pytest

from ragdemo.loaders import load_directory, load_file

SAMPLE = Path(__file__).parent.parent / "data" / "raw"


def test_text_loader_one_doc_with_title(tmp_path):
    f = tmp_path / "note.md"
    f.write_text("# My Title\n\nBody text.", encoding="utf-8")
    (doc,) = load_file(f, tmp_path)
    assert doc.id == "note.md"
    assert doc.format == "text"
    assert doc.metadata == {"title": "My Title"}
    assert "Body text." in doc.text


def test_json_loader_flattens_nested_objects(tmp_path):
    f = tmp_path / "items.json"
    f.write_text(json.dumps([
        {"id": "A-1", "name": "Tee", "tags": ["x", "y"], "ok": True,
         "parts": [{"n": "cotton", "pct": 100}], "attrs": {"fit": "slim"}},
        {"name": "No id"},
    ]), encoding="utf-8")
    first, second = load_file(f, tmp_path)
    assert first.id == "items.json:A-1"
    assert second.id == "items.json:1"
    assert first.text.splitlines() == [
        "id: A-1",
        "name: Tee",
        "tags: x, y",
        "ok: yes",
        "parts: n: cotton, pct: 100",
        "attrs: fit: slim",
    ]
    assert first.metadata == {"id": "A-1", "name": "Tee", "ok": True}


def test_csv_loader_one_doc_per_row(tmp_path):
    f = tmp_path / "stock.csv"
    f.write_text('sku,note\nA,"hello, world"\nB,x\n', encoding="utf-8")
    docs = load_file(f, tmp_path)
    assert [d.id for d in docs] == ["stock.csv:row1", "stock.csv:row2"]
    assert docs[0].text == "sku: A\nnote: hello, world"
    assert docs[0].metadata == {"sku": "A", "note": "hello, world", "table": "stock", "row": 1}


def test_unknown_extension_rejected(tmp_path):
    f = tmp_path / "x.docx"
    f.write_bytes(b"")
    with pytest.raises(ValueError, match=".pdf"):
        load_file(f)


def test_directory_skips_unsupported_files(tmp_path):
    (tmp_path / "a.txt").write_text("hi", encoding="utf-8")
    (tmp_path / "b.bin").write_bytes(b"\x00")
    assert [d.id for d in load_directory(tmp_path)] == ["a.txt"]


def test_pdf_loader_one_doc_per_page():
    docs = load_file(SAMPLE / "pdf" / "sustainability_report_2025.pdf", SAMPLE)
    assert [d.metadata["page"] for d in docs] == [1, 2, 3]
    assert docs[0].id == "pdf/sustainability_report_2025.pdf:p1"
    assert "Tecidos Minho (SUP-01)" in docs[0].text
    assert "Saigon Performance Fabrics" in docs[1].text


def test_sample_corpus_loads_and_ids_are_consistent():
    docs = load_directory(SAMPLE)
    assert len({d.id for d in docs}) == len(docs)
    assert Counter(d.format for d in docs) == {"text": 6, "json": 26, "csv": 353, "pdf": 5}

    by_table = lambda t: [d.metadata for d in docs if d.metadata.get("table") == t]
    products = {d.metadata["id"] for d in docs if d.id.startswith("json/products.json")}
    customers = {c["customer_id"] for c in by_table("customers")}
    skus = {i["sku"] for i in by_table("inventory")}

    for order in by_table("orders"):
        assert order["product_id"] in products
        assert order["customer_id"] in customers
        assert order["sku"] in skus
    for review in by_table("reviews"):
        assert review["product_id"] in products
        assert review["customer_id"] in customers
