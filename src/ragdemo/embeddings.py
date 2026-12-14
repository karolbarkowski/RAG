"""Local text embeddings. No API calls; the model runs on this machine.

The model is loaded on first use, so commands that never embed anything
(``ragdemo chunks``, BM25-only queries) do not pay the start-up cost.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=2)
def _model(name: str):
    from sentence_transformers import SentenceTransformer  # slow import, keep lazy
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    try:
        # Use the cached copy without contacting the model hub.
        return SentenceTransformer(name, device="cpu", local_files_only=True)
    except OSError:
        # Not downloaded yet: fetch it once (about 130 MB for the default model).
        return SentenceTransformer(name, device="cpu")


class Embedder:
    def __init__(self, model_name: str, query_prefix: str = "") -> None:
        self.model_name = model_name
        self.query_prefix = query_prefix

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _model(self.model_name).encode(
            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )

    def embed_query(self, text: str) -> np.ndarray:
        return _model(self.model_name).encode(
            self.query_prefix + text, normalize_embeddings=True, show_progress_bar=False
        )
