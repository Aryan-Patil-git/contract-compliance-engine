"""Neural embedding and cross-encoder reranking backend with graceful offline fallback."""

from __future__ import annotations

import os
from typing import List, Optional, Tuple
import numpy as np


class NeuralEmbeddingBackend:
    """Uses SentenceTransformers when installed & enabled, otherwise falls back cleanly."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
        self._model = None
        self.available = False
        if os.getenv("ENABLE_NEURAL_RETRIEVAL", "0") == "1":
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
                self.available = True
            except Exception:
                self.available = False

    def encode(self, texts: List[str]) -> np.ndarray:
        if not self.available or self._model is None:
            raise RuntimeError("SentenceTransformer backend is not enabled or installed.")
        vecs = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vecs, dtype=np.float32)


class NeuralCrossEncoderReranker:
    """Optional SentenceTransformers CrossEncoder reranker (e.g. BAAI/bge-reranker-base)."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
        self._model = None
        self.available = False
        if os.getenv("ENABLE_NEURAL_RETRIEVAL", "0") == "1":
            try:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name)
                self.available = True
            except Exception:
                self.available = False

    def score_pairs(self, query: str, passages: List[str]) -> List[float]:
        if not self.available or self._model is None:
            raise RuntimeError("CrossEncoder reranker is not enabled or installed.")
        pairs: List[Tuple[str, str]] = [(query, p) for p in passages]
        scores = self._model.predict(pairs)
        return [float(s) for s in scores]
