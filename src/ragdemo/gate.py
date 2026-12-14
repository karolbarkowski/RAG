"""Decide whether a prompt needs retrieval at all, without an LLM.

A nearest-neighbour classifier over example prompts: the incoming prompt is
embedded and compared with two small sets of examples, prompts that need
company knowledge ("retrieve") and prompts that do not ("skip"). Each side's
score is the mean similarity of its closest examples.

The gate is deliberately biased towards retrieving: it skips only when the
"skip" side wins by a clear margin, because attaching unneeded context costs
little while withholding needed context gives a wrong answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from ragdemo.embeddings import Embedder

_NEIGHBOURS = 3


@dataclass(frozen=True)
class GateDecision:
    retrieve: bool
    retrieve_score: float
    skip_score: float
    closest_example: str  # nearest example on the winning side


class RetrievalGate:
    def __init__(
        self, embedder: Embedder, retrieve: list[str], skip: list[str], margin: float
    ) -> None:
        self._embedder = embedder
        self._examples = {"retrieve": retrieve, "skip": skip}
        self._margin = margin
        self._vectors: dict[str, np.ndarray] | None = None  # embedded on first use

    @classmethod
    def from_yaml(cls, path: str | Path, embedder: Embedder, margin: float) -> "RetrievalGate":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(embedder, raw["retrieve"], raw["skip"], margin)

    @property
    def margin(self) -> float:
        return self._margin

    def _similarity(self, query: str) -> dict[str, np.ndarray]:
        if self._vectors is None:
            self._vectors = {
                side: self._embedder.embed_documents(texts)
                for side, texts in self._examples.items()
            }
        # Prompt and examples are the same kind of text, so both are embedded
        # the same way (no query prefix).
        q = self._embedder.embed_documents([query])[0]
        return {side: vectors @ q for side, vectors in self._vectors.items()}

    def neighbours(self, query: str) -> dict[str, list[tuple[str, float]]]:
        """The closest examples on each side, the ones ``decide`` averages."""
        return {
            side: [
                (self._examples[side][int(i)], float(sims[i]))
                for i in np.argsort(sims)[::-1][:_NEIGHBOURS]
            ]
            for side, sims in self._similarity(query).items()
        }

    def decide(self, query: str) -> GateDecision:
        similarity = self._similarity(query)
        score = {
            side: float(np.sort(sims)[-_NEIGHBOURS:].mean()) for side, sims in similarity.items()
        }
        retrieve = score["skip"] - score["retrieve"] <= self._margin
        side = "retrieve" if retrieve else "skip"
        closest = self._examples[side][int(similarity[side].argmax())]
        return GateDecision(retrieve, score["retrieve"], score["skip"], closest)
