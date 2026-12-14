"""Which chunking strategy applies to which source format."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ragdemo.chunking.base import Chunker, create_chunker
from ragdemo.core.types import Chunk, Document

Spec = dict[str, Any]  # {"strategy": "<name>", **constructor params}


@dataclass
class ChunkingConfig:
    default: Spec
    by_format: dict[str, Spec] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ChunkingConfig":
        return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8"))["chunking"])

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ChunkingConfig":
        return cls(default=raw["default"], by_format=raw.get("by_format") or {})

    def with_override(self, fmt: str, spec: Spec) -> "ChunkingConfig":
        """Copy of this config with one format's strategy replaced."""
        return ChunkingConfig(self.default, {**self.by_format, fmt: spec})

    def spec_for(self, fmt: str) -> Spec:
        return self.by_format.get(fmt, self.default)

    def chunker_for(self, fmt: str) -> Chunker:
        spec = dict(self.spec_for(fmt))
        return create_chunker(spec.pop("strategy"), **spec)

    def chunk(self, docs: list[Document]) -> list[Chunk]:
        chunkers: dict[str, Chunker] = {}
        chunks: list[Chunk] = []
        for doc in docs:
            chunker = chunkers.get(doc.format) or chunkers.setdefault(
                doc.format, self.chunker_for(doc.format)
            )
            chunks.extend(chunker.chunk(doc))
        return chunks

    def fingerprint(self) -> str:
        """Short stable id of this configuration.

        Indexes are stored under this id, so indexes built with different
        chunking setups live side by side and can be compared.
        """
        canonical = json.dumps(
            {"default": self.default, "by_format": self.by_format}, sort_keys=True
        )
        return hashlib.sha256(canonical.encode()).hexdigest()[:10]
