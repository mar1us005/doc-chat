"""Text embeddings computed locally, so the documents never leave the server.

The default model is multilingual (Romanian included) and small enough for a CPU: 384 numbers per text. It is
downloaded once, on first use, into DOC_CHAT_MODELS (default: the fastembed cache). Needs the `semantic` extra:
pip install -e ".[semantic]"
"""
from __future__ import annotations

import math
import os
from typing import Protocol

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]:
        """One unit-length vector per text."""


def unit(vector: list[float]) -> list[float]:
    length = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / length for value in vector]


class LocalEmbedder:
    """fastembed (ONNX Runtime) model; loaded lazily because loading takes a few seconds."""

    def __init__(self, model: str | None = None, cache_dir: str | None = None):
        self.name = model or os.environ.get("DOC_CHAT_EMBED_MODEL", DEFAULT_MODEL)
        self.cache_dir = cache_dir or os.environ.get("DOC_CHAT_MODELS") or None
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as error:  # pragma: no cover - depends on the installed extras
                raise RuntimeError('Căutarea semantică cere pachetele opționale: pip install -e ".[semantic]"') from error
            self._model = TextEmbedding(self.name, cache_dir=self.cache_dir)
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [unit([float(value) for value in vector]) for vector in self._load().embed(texts)]
