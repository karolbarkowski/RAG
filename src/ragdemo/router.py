"""The router: which retrievers does this prompt need?

Text search (BM25, vector) is cheap and its results are filtered by the
reranker, so it always runs. The structured retrievers run only when they
recognise something to answer: the graph when the prompt names a catalog
entity, SQL when the prompt matches one of its question templates.

The decision is rule-based: the entity linker finds what the prompt names,
and each structured retriever says whether it can answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ragdemo.entities import Entity, EntityLinker
from ragdemo.retrievers.base import Retriever


@dataclass(frozen=True)
class Route:
    entities: list[Entity] = field(default_factory=list)
    text: list[str] = field(default_factory=list)  # text retrievers to run
    structured: dict[str, str] = field(default_factory=dict)  # retriever -> why it runs
    skipped: list[str] = field(default_factory=list)  # structured retrievers with no match


class Router:
    def __init__(self, linker: EntityLinker, retrievers: dict[str, Retriever]) -> None:
        self._linker = linker
        self._retrievers = retrievers

    def route(
        self, query: str, only: list[str] | None = None, exclude: tuple[str, ...] = ()
    ) -> Route:
        # Records in a closed table are not recognised either: customer C-011
        # must not turn into a name for someone who may not read customers.csv.
        closed = {Path(file).stem for file in exclude}
        entities = [e for e in self._linker.link(query) if f"{e.type}s" not in closed]
        route = Route(entities=entities)
        for name, retriever in self._retrievers.items():
            if only and name not in only:
                continue
            if not retriever.structured:
                route.text.append(name)
                continue
            reason = retriever.match(query, entities, exclude)
            if reason:
                route.structured[name] = reason
            else:
                route.skipped.append(name)
        return route
