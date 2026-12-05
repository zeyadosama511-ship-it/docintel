"""Turn text into vectors (lists of numbers) that capture its meaning.

Texts with similar meaning get vectors that point in a similar direction,
even if they use different words, or even different languages.
The model runs locally on CPU: free, no API key, no rate limits.
"""
from functools import lru_cache
from typing import Protocol

import numpy as np

from app.config import settings


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class E5Embedder:
    """multilingual-e5 models expect a "passage: " / "query: " prefix on every input."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # heavy import, load lazily

        self._model = SentenceTransformer(model_name, device="cpu")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(
            [f"passage: {t}" for t in texts], normalize_embeddings=True, batch_size=16
        ).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._model.encode(f"query: {text}", normalize_embeddings=True).astype(np.float32)


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return E5Embedder(settings.embedding_model)
