"""Everything read from the YAML config, in one place."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from ragdemo.chunking import ChunkingConfig
from ragdemo.chunking.headers import add_headers
from ragdemo.core.types import Chunk, Document


@dataclass(frozen=True)
class Settings:
    chunking: ChunkingConfig
    data_dir: Path = Path("data/raw")
    index_root: Path = Path("data/index")
    top_k: int = 5
    candidates: int = 20
    rrf_k: int = 60
    max_context_words: int = 600
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = ""
    min_similarity: float = 0.0
    gate_enabled: bool = True
    gate_examples: Path = Path("config/gate_examples.yaml")
    gate_margin: float = 0.05
    rerank_enabled: bool = True
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"
    rerank_candidates: int = 20
    rerank_min_score: float = -10.0
    headers_enabled: bool = True
    audience: str = "staff"
    restricted_sources: tuple[str, ...] = ()
    guard_enabled: bool = True
    diversity_enabled: bool = True
    diversity_threshold: float = 0.8

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Settings":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        paths = raw.get("paths", {})
        retrieval = raw.get("retrieval", {})
        embedding = raw.get("embedding", {})
        gate = raw.get("gate", {})
        rerank = raw.get("rerank", {})
        access = raw.get("access", {})
        diversity = raw.get("diversity", {})
        return cls(
            audience=access.get("audience", cls.audience),
            restricted_sources=tuple(access.get("restricted", cls.restricted_sources)),
            guard_enabled=raw.get("guard", {}).get("enabled", cls.guard_enabled),
            diversity_enabled=diversity.get("enabled", cls.diversity_enabled),
            diversity_threshold=diversity.get("threshold", cls.diversity_threshold),
            headers_enabled=raw.get("headers", {}).get("enabled", cls.headers_enabled),
            gate_enabled=gate.get("enabled", cls.gate_enabled),
            gate_examples=Path(gate.get("examples", cls.gate_examples)),
            gate_margin=gate.get("margin", cls.gate_margin),
            rerank_enabled=rerank.get("enabled", cls.rerank_enabled),
            rerank_model=rerank.get("model", cls.rerank_model),
            rerank_candidates=rerank.get("candidates", cls.rerank_candidates),
            rerank_min_score=rerank.get("min_score", cls.rerank_min_score),
            chunking=ChunkingConfig.from_dict(raw["chunking"]),
            data_dir=Path(paths.get("data", cls.data_dir)),
            index_root=Path(paths.get("index", cls.index_root)),
            top_k=retrieval.get("top_k", cls.top_k),
            candidates=retrieval.get("candidates", cls.candidates),
            rrf_k=retrieval.get("rrf_k", cls.rrf_k),
            max_context_words=raw.get("context", {}).get("max_words", cls.max_context_words),
            embedding_model=embedding.get("model", cls.embedding_model),
            query_prefix=embedding.get("query_prefix", cls.query_prefix),
            min_similarity=embedding.get("min_similarity", cls.min_similarity),
        )

    def with_chunker(self, fmt: str, spec: dict) -> "Settings":
        return replace(self, chunking=self.chunking.with_override(fmt, spec))

    def chunk(self, docs: list[Document]) -> list[Chunk]:
        """Documents to chunks: the configured strategies, then the chunk headers."""
        chunks = self.chunking.chunk(docs)
        return add_headers(chunks, docs) if self.headers_enabled else chunks

    def excluded_for(self, audience: str | None = None) -> tuple[str, ...]:
        """The files this audience may not be shown. Staff see everything."""
        return () if (audience or self.audience) == "staff" else self.restricted_sources

    @property
    def index_id(self) -> str:
        """Identifies everything an index depends on: chunking, headers, embedding model."""
        key = f"{self.chunking.fingerprint()}|{self.embedding_model}|{self.headers_enabled}"
        return hashlib.sha256(key.encode()).hexdigest()[:10]

    @property
    def index_dir(self) -> Path:
        return self.index_root / self.index_id
