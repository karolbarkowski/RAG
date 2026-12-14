from pathlib import Path

import pytest

from ragdemo.chunking import ChunkingConfig, available_strategies, create_chunker
from ragdemo.chunking.base import word_count
from ragdemo.core import Document

CONFIG = Path(__file__).parent.parent / "config" / "default.yaml"


def doc(text: str, fmt: str = "text") -> Document:
    return Document(id="d1", text=text, source="mem", format=fmt, metadata={"k": "v"})


def test_builtins_registered():
    assert available_strategies() == ["fixed", "record", "recursive", "sentence"]


def test_unknown_strategy_lists_available():
    with pytest.raises(ValueError, match="recursive"):
        create_chunker("nope")


def test_record_keeps_document_whole():
    chunks = create_chunker("record").chunk(doc("a b c. d e f.", "csv"))
    assert [c.text for c in chunks] == ["a b c. d e f."]


def test_fixed_window_and_overlap():
    text = " ".join(str(i) for i in range(10))
    assert create_chunker("fixed", size=4, overlap=1).split(text) == [
        "0 1 2 3",
        "3 4 5 6",
        "6 7 8 9",
    ]


def test_fixed_rejects_bad_overlap():
    with pytest.raises(ValueError):
        create_chunker("fixed", size=4, overlap=4)


def test_sentence_never_cuts_mid_sentence():
    text = "One two three. Four five six. Seven eight nine. Ten eleven twelve."
    out = create_chunker("sentence", size=6).split(text)
    assert out == ["One two three. Four five six.", "Seven eight nine. Ten eleven twelve."]


def test_sentence_overlap_repeats_last_sentence():
    text = "A a. B b. C c. D d."
    out = create_chunker("sentence", size=6, overlap_sentences=1).split(text)
    assert out == ["A a. B b. C c.", "C c. D d."]


def test_recursive_keeps_paragraphs_that_fit():
    text = "Short para one.\n\nShort para two.\n\n" + " ".join(["w"] * 12)
    out = create_chunker("recursive", size=6).split(text)
    assert out[0] == "Short para one. Short para two."
    assert all(word_count(c) <= 6 for c in out)
    assert sum(word_count(c) for c in out) == word_count(text)


def test_recursive_overlap_stays_within_size():
    text = "\n\n".join(f"p{i} a b" for i in range(6))
    out = create_chunker("recursive", size=6, overlap=3).split(text)
    assert out[0] == "p0 a b p1 a b"
    assert out[1].startswith("p1 a b")
    assert all(word_count(c) <= 6 for c in out)


def test_chunk_metadata_and_ids():
    chunks = create_chunker("fixed", size=2).chunk(doc("a b c d"))
    assert [c.id for c in chunks] == ["d1#0", "d1#1"]
    assert chunks[1].metadata == {
        "k": "v",
        "source": "mem",
        "format": "text",
        "chunker": "fixed",
        "chunk_index": 1,
    }


def test_config_picks_strategy_per_format():
    cfg = ChunkingConfig.from_yaml(CONFIG)
    assert cfg.chunker_for("csv").name == "record"
    assert cfg.chunker_for("pdf").name == "sentence"
    assert cfg.chunker_for("something-new").name == "recursive"


def test_override_changes_strategy_and_fingerprint():
    cfg = ChunkingConfig.from_yaml(CONFIG)
    swapped = cfg.with_override("text", {"strategy": "fixed", "size": 50})
    assert swapped.chunker_for("text").name == "fixed"
    assert cfg.chunker_for("text").name == "recursive"
    assert swapped.fingerprint() != cfg.fingerprint()


def test_config_chunks_mixed_documents():
    cfg = ChunkingConfig.from_yaml(CONFIG)
    chunks = cfg.chunk([doc("row text", "csv"), doc("Some prose here.", "text")])
    assert [c.metadata["chunker"] for c in chunks] == ["record", "recursive"]
