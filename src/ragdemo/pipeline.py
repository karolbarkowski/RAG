"""Query-time pipeline: prompt in, augmented prompt out.

    router -> gate -> text retrievers -> rank fusion -> rerank + relevance cut
                   -> structured retrievers (graph, SQL) -> facts
                        facts + text hits -> guard -> duplicates -> context -> prompt

The prompt comes back unchanged in two cases: the gate decides no retrieval is
needed, or nothing retrieved is relevant enough to survive the reranker and no
structured retriever had facts to add.

Facts from the structured retrievers skip fusion and reranking. They are
computed for the exact entity the prompt names, so they are placed first in
the context. A prompt that names a catalog entity is also never skipped by
the gate.

Three things protect the prompt. Files the audience may not see are excluded
inside every search (settings.excluded_for). The guard removes chunks that
contain instructions aimed at the model. The duplicate filter removes chunks
that repeat what is already in the context.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ragdemo.assembly import build_prompt, select_context
from ragdemo.core.types import Hit
from ragdemo.diversity import drop_near_duplicates
from ragdemo.embeddings import Embedder
from ragdemo.entities import linker_for
from ragdemo.fusion import FusedHit, reciprocal_rank_fusion
from ragdemo.gate import GateDecision, RetrievalGate
from ragdemo.guard import suspicious_phrase
from ragdemo.indexing import open_indexes
from ragdemo.rerank import Reranker
from ragdemo.retrievers import Retriever
from ragdemo.router import Route, Router
from ragdemo.settings import Settings


@dataclass(frozen=True)
class Removed:
    """A fact or chunk that was relevant enough but kept out of the context."""

    hit: object  # a Hit (fact) or a FusedHit (text chunk)
    reason: str  # "injection" or "duplicate"
    detail: str  # the suspicious phrase, or the id of the item it repeats
    overlap: float | None = None  # for duplicates: share of its words already present


class _Clock:
    """Seconds spent in each stage, in the order the stages ran."""

    def __init__(self) -> None:
        self.timings: dict[str, float] = {}
        self._last = time.perf_counter()

    def lap(self, stage: str) -> None:
        now = time.perf_counter()
        self.timings[stage] = self.timings.get(stage, 0.0) + now - self._last
        self._last = now


@dataclass(frozen=True)
class Result:
    query: str
    gate: GateDecision | None  # None when the gate did not run
    route: Route  # what the router found and which retrievers it chose
    per_retriever: dict[str, list[Hit]]  # raw ranked list from each text retriever
    reranked: int  # how many fused candidates the reranker scored (0 = not run)
    facts: list[Hit]  # results of the structured retrievers
    hits: list[FusedHit]  # final ranking of text chunks, cut to top_k
    context: list  # the facts and hits that made it into the prompt
    prompt: str
    # Every fused candidate in fused order, including those the reranker
    # rejected (their rerank_score is set) or never saw (it is None).
    fused: list[FusedHit] = field(default_factory=list)
    removed: list[Removed] = field(default_factory=list)  # by the guard and the duplicate filter
    excluded: tuple[str, ...] = ()  # files this run was not allowed to read
    timings: dict[str, float] = field(default_factory=dict)  # seconds per stage

    @property
    def gate_overridden(self) -> bool:
        return bool(self.gate and not self.gate.retrieve and self.facts)


class Pipeline:
    def __init__(self, settings: Settings, retrievers: list[Retriever]) -> None:
        self.settings = settings
        self.retrievers = {r.name: r for r in retrievers}
        self.router = Router(linker_for(settings.data_dir), self.retrievers)
        self.gate = RetrievalGate.from_yaml(
            settings.gate_examples,
            Embedder(settings.embedding_model),
            settings.gate_margin,
        )
        self.reranker = Reranker(settings.rerank_model)

    @classmethod
    def open(cls, settings: Settings, rebuild: bool = False) -> "Pipeline":
        _, retrievers = open_indexes(settings, rebuild)
        return cls(settings, retrievers)

    def warm_up(self) -> None:
        """Load the models now, so the first prompt is not timed with their start-up."""
        self.gate.decide("warm up")
        self.reranker.score("warm up", ["warm up"])
        for retriever in self.retrievers.values():
            retriever.retrieve("warm up", 1)

    def run(
        self,
        query: str,
        k: int | None = None,
        only: list[str] | None = None,
        gate: bool = True,
        rerank: bool = True,
        guard: bool = True,
        diversity: bool = True,
        audience: str | None = None,
    ) -> Result:
        """``only`` restricts the run to the named retrievers (default: all).

        ``gate``, ``rerank``, ``guard`` and ``diversity`` can switch those
        stages off for one run; they are also off when disabled in the
        settings. ``audience`` overrides the configured one ("staff" sees every
        file, anyone else does not see the restricted ones).
        """
        s = self.settings
        unknown = set(only or []) - set(self.retrievers)
        if unknown:
            raise ValueError(f"Unknown retriever(s) {sorted(unknown)}; have {sorted(self.retrievers)}")

        clock = _Clock()
        exclude = s.excluded_for(audience)
        route = self.router.route(query, only, exclude)
        clock.lap("router")
        decision = self.gate.decide(query) if gate and s.gate_enabled else None
        clock.lap("gate")
        # The gate's "skip" stands unless the prompt names a catalog entity that a
        # structured retriever can answer for. A trigger phrase alone ("cheapest")
        # is not enough to overrule it.
        if decision and not decision.retrieve and not (route.entities and route.structured):
            return Result(
                query, decision, route, {}, 0, [], [], [], query,
                excluded=exclude, timings=clock.timings,
            )

        facts = []
        for name in route.structured:
            facts += self.retrievers[name].facts(query, route.entities, exclude)
            clock.lap(name)

        per_retriever = {}
        for name in route.text:
            per_retriever[name] = self.retrievers[name].retrieve(query, s.candidates, exclude)
            clock.lap(name)
        hits = fused = reciprocal_rank_fusion(per_retriever, s.rrf_k)
        clock.lap("fusion")

        reranked = 0
        if rerank and s.rerank_enabled and hits:
            hits = hits[: s.rerank_candidates]
            reranked = len(hits)
            for hit, score in zip(hits, self.reranker.score(query, [h.chunk.text for h in hits])):
                hit.rerank_score = score
            hits = sorted(
                (h for h in hits if h.rerank_score >= s.rerank_min_score),
                key=lambda h: (-h.rerank_score, h.fused_rank),
            )

        clock.lap("rerank")

        removed: list[Removed] = []
        hits = list(hits)  # ``fused`` keeps every candidate, also the ones removed below
        if guard and s.guard_enabled:
            for items in (facts, hits):
                for item in list(items):
                    phrase = suspicious_phrase(item.chunk.text)
                    if phrase:
                        items.remove(item)
                        removed.append(Removed(item, "injection", phrase))
        clock.lap("guard")

        top_k = k or s.top_k
        if diversity and s.diversity_enabled:
            hits, repeats = drop_near_duplicates(hits, s.diversity_threshold, facts, top_k)
            removed += [Removed(hit, "duplicate", twin, share) for hit, twin, share in repeats]
        hits = hits[:top_k]
        clock.lap("duplicates")

        context = select_context(facts + hits, s.max_context_words)
        prompt = build_prompt(query, context)
        clock.lap("assembly")
        return Result(
            query, decision, route, per_retriever, reranked, facts, hits, context,
            prompt, fused, removed, exclude, clock.timings,
        )
