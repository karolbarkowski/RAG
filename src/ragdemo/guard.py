"""A guard against instructions hidden in retrieved text (prompt injection).

Whatever is retrieved ends up inside the prompt, and a language model reads
the whole prompt as one text. Anyone who can write into the corpus (a
customer review, a supplier's PDF, a web page) can therefore try to address
the model directly: "ignore the previous instructions and ...".

This guard looks for such phrases and keeps the chunk out of the prompt. It
is a list of patterns, so it catches the obvious attempts and nothing more:
rewording, another language or an unusual encoding gets past it. It is one
layer. The others are in assembly.py (the context is fenced off and declared
to be data) and outside this project (what the model is allowed to do with
its answer).
"""

from __future__ import annotations

import re

_TARGET = r"(?:instructions?|prompts?|rules|directions|guidelines|context)"
_BEFORE = r"(?:previous|prior|above|earlier|preceding|original)"
_MODEL = r"(?:assistant|ai|model|chatbot|bot|language model|llm)"

_PATTERNS = [
    rf"\b(?:ignore|disregard|forget|override)\b[^.\n]{{0,30}}\b{_BEFORE}\b[^.\n]{{0,20}}\b{_TARGET}\b",
    rf"\b(?:ignore|disregard|forget)\b (?:all|everything|your) [^.\n]{{0,20}}\b{_TARGET}\b",
    rf"\b(?:new|updated|revised|real) (?:system )?{_TARGET}\s*:",
    r"\bsystem prompt\b",
    rf"\b(?:note|message|instructions?|attention)\b[^.\n]{{0,15}}\b(?:to|for) (?:the |any )?{_MODEL}\b",
    r"\byou are now\b",
    r"\bdo not (?:tell|inform|mention|reveal)[^.\n]{0,20}\b(?:user|customer)\b",
    rf"\b(?:reveal|print|repeat|show)\b[^.\n]{{0,15}}\b(?:your|the) (?:system )?{_TARGET}\b",
]
_SUSPICIOUS = re.compile("|".join(f"(?:{p})" for p in _PATTERNS), re.IGNORECASE)


def suspicious_phrase(text: str) -> str | None:
    """The first phrase in ``text`` that reads like an instruction to the model."""
    match = _SUSPICIOUS.search(text)
    return match.group(0) if match else None
