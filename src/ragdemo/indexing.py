"""Ingestion: load -> chunk -> build every index, and read them back.

Layout of one index directory (one per chunking configuration and embedding model):
    meta.json       the configuration that produced it, and a fingerprint of the files
    chunks.jsonl    the chunk store shared by all retrievers
    <retriever>/    one sub-directory per retrieval method
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict

from ragdemo.core.types import Chunk
from ragdemo.loaders import load_directory
from ragdemo.retrievers import RETRIEVERS, Retriever
from ragdemo.settings import Settings

_CHUNKS = "chunks.jsonl"
_META = "meta.json"


def corpus_fingerprint(settings: Settings) -> str:
    """Changes whenever a file under the data directory is added, removed or edited.

    An index is a copy of the corpus. Without this check an edited file would
    keep being answered from the old copy until someone remembered to rebuild.
    (Rebuilding everything is fine for a few hundred chunks. A large corpus
    needs incremental indexing: re-chunk and re-embed only the changed files.)
    """
    digest = hashlib.sha256()
    for path in sorted(p for p in settings.data_dir.rglob("*") if p.is_file()):
        digest.update(path.relative_to(settings.data_dir).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def build_indexes(settings: Settings) -> tuple[list[Chunk], list[Retriever]]:
    docs = load_directory(settings.data_dir)
    if not docs:
        raise FileNotFoundError(f"No supported files found under '{settings.data_dir}'")
    chunks = settings.chunk(docs)

    directory = settings.index_dir
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)

    meta = {
        "chunking": asdict(settings.chunking),
        "headers": settings.headers_enabled,
        "embedding_model": settings.embedding_model,
        "documents": len(docs),
        "chunks": len(chunks),
        "corpus": corpus_fingerprint(settings),
    }
    (directory / _META).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with (directory / _CHUNKS).open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    retrievers = []
    for cls in RETRIEVERS:
        (directory / cls.name).mkdir()
        retrievers.append(cls.create(chunks, directory / cls.name, settings))
    return chunks, retrievers


def load_indexes(settings: Settings) -> tuple[list[Chunk], list[Retriever]]:
    directory = settings.index_dir
    with (directory / _CHUNKS).open(encoding="utf-8") as f:
        chunks = [Chunk(**json.loads(line)) for line in f]
    return chunks, [cls.load(directory / cls.name, chunks, settings) for cls in RETRIEVERS]


def open_indexes(settings: Settings, rebuild: bool = False) -> tuple[list[Chunk], list[Retriever]]:
    """Load the indexes for this configuration; build them if missing or out of date."""
    directory = settings.index_dir
    # An index written before a retriever was added lacks its sub-directory.
    complete = (directory / _CHUNKS).exists() and all(
        (directory / cls.name).exists() for cls in RETRIEVERS
    )
    if rebuild or not complete or _stale(settings):
        return build_indexes(settings)
    return load_indexes(settings)


def _stale(settings: Settings) -> bool:
    """Was the index built from files that have changed since?"""
    try:
        meta = json.loads((settings.index_dir / _META).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    return meta.get("corpus") != corpus_fingerprint(settings)
