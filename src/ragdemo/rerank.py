"""Second-stage ranking with a cross-encoder.

The retrievers score the prompt and each chunk separately (keywords, or two
independent embeddings). A cross-encoder reads the prompt and one chunk
together and outputs a single relevance score, which is slower but far more
accurate. It is therefore run only on the few candidates that survive fusion.

Unlike fused ranks, its scores are comparable between prompts, so a fixed
threshold can discard chunks that are simply not relevant.
"""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=2)
def _model(name: str):
    from sentence_transformers import CrossEncoder  # slow import, keep lazy
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    try:
        return CrossEncoder(name, device="cpu", local_files_only=True)
    except OSError:
        return CrossEncoder(name, device="cpu")  # first use: download once


class Reranker:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def score(self, query: str, texts: list[str]) -> list[float]:
        """One relevance score per text; higher is more relevant."""
        if not texts:
            return []
        scores = _model(self.model_name).predict(
            [(query, text) for text in texts], show_progress_bar=False
        )
        return [float(s) for s in scores]
