"""Tokenizer for keyword search.

Lowercases, drops stopwords and stems, so "returning jackets" matches
"return" and "jacket". Hyphenated codes such as SKUs are kept whole as well
as split ("TS-1042" -> "ts-1042", "ts", "1042"): the whole form is rare in the
corpus, so an exact match on it scores very high.
"""

from __future__ import annotations

import re
from functools import lru_cache

import snowballstemmer

_TOKEN = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
_STEMMER = snowballstemmer.stemmer("english")

STOPWORDS = frozenset(
    """a about above after again all am an and any are as at be because been before being
    below between both but by can did do does doing down during each few for from further
    had has have having he her here hers him his how i if in into is it its just me more
    most my no nor not of off on once only or other our ours out over own same she should
    so some such than that the their theirs them then there these they this those through
    to too under until up very was we were what when where which while who whom why will
    with would you your yours""".split()
)


@lru_cache(maxsize=50_000)
def _stem(word: str) -> str:
    return _STEMMER.stemWord(word)


def _tokens_of(word: str) -> list[str]:
    """Index tokens for one lowercased word; empty for a stopword."""
    tokens: list[str] = []
    parts = word.split("-")
    if len(parts) > 1:
        tokens.append(word)
    for part in parts:
        if part not in STOPWORDS:
            tokens.append(part if any(c.isdigit() for c in part) else _stem(part))
    return tokens


def tokenize(text: str) -> list[str]:
    return [t for word in _TOKEN.findall(text.lower()) for t in _tokens_of(word)]


def token_spans(text: str) -> list[tuple[int, int, list[str]]]:
    """(start, end, tokens) for every word of ``text``: which characters became
    which tokens. Used to explain a query and to highlight matches in a chunk."""
    return [
        (m.start(), m.end(), _tokens_of(m.group().lower())) for m in _TOKEN.finditer(text)
    ]
