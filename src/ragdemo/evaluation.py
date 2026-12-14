"""Measure the pipeline against questions with known answers.

For every question the evaluation asks one thing: did the text that answers
it end up in the augmented prompt? It reports that for several variants of
the pipeline, from a single retriever up to everything switched on, so the
contribution of each stage is visible.

    answered    share of answerable questions whose answer is in the context
    first       share where the first context item is a correct one
    unchanged   share of off-topic prompts returned without any context

There is no LLM, so nothing here measures the quality of a final answer;
only whether the model would have been given what it needs.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ragdemo.pipeline import Pipeline, Result

# name -> arguments for Pipeline.run
VARIANTS: dict[str, dict] = {
    "bm25 only": dict(only=["bm25"], gate=False, rerank=False),
    "vector only": dict(only=["vector"], gate=False, rerank=False),
    "bm25 + vector (fused)": dict(only=["bm25", "vector"], gate=False, rerank=False),
    "+ reranker": dict(only=["bm25", "vector"], gate=False),
    "+ graph and SQL": dict(gate=False),
    "+ gate (full pipeline)": dict(),
}
FULL = "+ gate (full pipeline)"


@dataclass(frozen=True)
class Question:
    prompt: str
    category: str
    expect: tuple[dict, ...] = ()  # empty = off-topic, the prompt should be unchanged

    @property
    def answerable(self) -> bool:
        return bool(self.expect)


@dataclass
class Outcome:
    question: Question
    correct: bool
    first: bool  # answerable questions only: is the first context item correct?
    context: list[str] = field(default_factory=list)  # ids of what was attached
    gate_skipped: bool = False


def load_questions(path: str | Path) -> list[Question]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return [
        Question(item["prompt"], item["category"], tuple(item.get("expect") or ()))
        for item in raw
    ]


def _matches(chunk, expectation: dict) -> bool:
    text = chunk.text.lower()
    return chunk.id.startswith(expectation["source"]) and all(
        s.lower() in text for s in expectation.get("contains", [])
    )


def judge(question: Question, result: Result) -> Outcome:
    ids = [hit.chunk.id for hit in result.context]
    skipped = bool(result.gate and not result.gate.retrieve)
    if not question.answerable:
        return Outcome(question, result.prompt == question.prompt, False, ids, skipped)
    relevant = [
        any(_matches(hit.chunk, e) for e in question.expect) for hit in result.context
    ]
    return Outcome(question, any(relevant), bool(relevant) and relevant[0], ids, skipped)


def evaluate(pipeline: Pipeline, questions: list[Question]) -> dict[str, list[Outcome]]:
    return {
        name: [judge(q, pipeline.run(q.prompt, **args)) for q in questions]
        for name, args in VARIANTS.items()
    }


def _share(outcomes: list[Outcome], attribute: str = "correct") -> str:
    if not outcomes:
        return "-"
    hits = sum(1 for o in outcomes if getattr(o, attribute))
    return f"{100 * hits / len(outcomes):.0f}% ({hits}/{len(outcomes)})"


def report(results: dict[str, list[Outcome]], failures: bool = True) -> str:
    lines = []
    total = len(next(iter(results.values())))
    lines.append(f"{total} questions\n")
    lines.append(f"{'variant':<26}{'answered':>15}{'first':>15}{'unchanged':>15}")
    for name, outcomes in results.items():
        answerable = [o for o in outcomes if o.question.answerable]
        off_topic = [o for o in outcomes if not o.question.answerable]
        lines.append(
            f"{name:<26}{_share(answerable):>15}{_share(answerable, 'first'):>15}"
            f"{_share(off_topic):>15}"
        )

    by_category: dict[str, dict[str, list[Outcome]]] = defaultdict(dict)
    for name, outcomes in results.items():
        for outcome in outcomes:
            by_category[outcome.question.category].setdefault(name, []).append(outcome)
    short = {name: name.split(" (")[0] for name in results}
    lines.append("\ncorrect by category:")
    lines.append(f"{'':<11}" + "".join(f"{short[n]:>19}" for n in results))
    for category, per_variant in by_category.items():
        lines.append(
            f"{category:<11}" + "".join(f"{_share(per_variant[n]):>19}" for n in results)
        )

    if failures:
        failed = [o for o in results[FULL] if not o.correct]
        lines.append(f"\nfailures of the full pipeline: {len(failed)}")
        for o in failed:
            if o.question.answerable:
                why = "gate skipped retrieval" if o.gate_skipped else (
                    "nothing attached" if not o.context else "attached: " + ", ".join(o.context)
                )
            else:
                why = "attached: " + ", ".join(o.context)
            lines.append(f"- [{o.question.category}] {o.question.prompt}\n    {why}")
    return "\n".join(lines)
