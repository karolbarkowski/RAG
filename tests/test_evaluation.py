from pathlib import Path

import pytest

from ragdemo.core import Chunk, Hit
from ragdemo.evaluation import FULL, VARIANTS, Question, judge, load_questions, report
from ragdemo.pipeline import Result
from ragdemo.router import Route

QUESTIONS = Path(__file__).parent.parent / "eval" / "questions.yaml"


def result(prompt: str, *chunks: tuple[str, str]) -> Result:
    context = [Hit(Chunk(i, i, text), 1.0, "bm25") for i, text in chunks]
    final = prompt if not context else "augmented " + prompt
    return Result(prompt, None, Route(), {}, 0, [], [], context, final)


def test_judge_needs_source_and_text_to_match():
    q = Question("q", "text", ({"source": "text/a.md", "contains": ["30 Days"]},))
    assert judge(q, result("q", ("text/a.md#0", "you have 30 days"))).correct
    assert not judge(q, result("q", ("text/b.md#0", "you have 30 days"))).correct
    assert not judge(q, result("q", ("text/a.md#0", "you have 14 days"))).correct
    assert not judge(q, result("q")).correct


def test_judge_first_is_about_the_top_context_item():
    q = Question("q", "text", ({"source": "text/a.md"},))
    outcome = judge(q, result("q", ("text/b.md#0", "x"), ("text/a.md#1", "y")))
    assert outcome.correct and not outcome.first


def test_off_topic_is_correct_only_when_unchanged():
    q = Question("hi", "off_topic")
    assert judge(q, result("hi")).correct
    assert not judge(q, result("hi", ("text/a.md#0", "x"))).correct


def test_question_file_is_well_formed():
    questions = load_questions(QUESTIONS)
    assert len(questions) >= 60
    assert len({q.prompt for q in questions}) == len(questions)
    assert all(q.answerable or q.category == "off_topic" for q in questions)
    for q in questions:
        for expectation in q.expect:
            assert expectation["source"].split("/")[0].split(":")[0] in {
                "text", "pdf", "json", "csv", "graph", "sql",
            }


def test_full_pipeline_stays_above_its_measured_level(pipeline):
    # Measured with the default config: 52/57 answered, 12/14 unchanged.
    # A floor slightly below that, so a real regression fails the suite.
    questions = load_questions(QUESTIONS)
    outcomes = [judge(q, pipeline.run(q.prompt, **VARIANTS[FULL])) for q in questions]
    answerable = [o for o in outcomes if o.question.answerable]
    off_topic = [o for o in outcomes if not o.question.answerable]
    assert sum(o.correct for o in answerable) >= 50
    assert sum(o.correct for o in off_topic) >= 11
    assert "failures of the full pipeline" in report({FULL: outcomes})
