"""Three ways to find the passages for a question, all returning only passages that pass a relevance threshold.

- bm25:   words in common (fast, exact, but misses synonyms and paraphrases)
- vector: meaning, through embeddings (finds paraphrases, but can drift towards loosely related text)
- hybrid: both lists merged with Reciprocal Rank Fusion, so a passage ranked well by either method comes up
"""
from __future__ import annotations

import os
from collections.abc import Callable
from typing import Protocol

from .documents import Chunk
from .search import Index

MIN_BM25 = 1.0
MIN_SIMILARITY = float(os.environ.get("DOC_CHAT_MIN_SIMILARITY", 0.35))
RRF_K = 60  # the usual constant: dampens the weight of the very first ranks
CANDIDATES = 10

MODES = ("bm25", "vector", "hybrid")


class Retriever(Protocol):
    name: str

    def search(self, question: str, limit: int = 4) -> list[tuple[Chunk, float]]: ...


class BM25Retriever:
    name = "bm25"

    def __init__(self, index: Index, threshold: float = MIN_BM25):
        self.index, self.threshold = index, threshold

    def search(self, question: str, limit: int = 4) -> list[tuple[Chunk, float]]:
        return [(chunk, score) for chunk, score in self.index.search(question, limit) if score >= self.threshold]


class VectorRetriever:
    name = "vector"

    def __init__(self, store, embed_query: Callable[[str], list[float]], threshold: float = MIN_SIMILARITY):
        self.store, self.embed_query, self.threshold = store, embed_query, threshold

    def search(self, question: str, limit: int = 4) -> list[tuple[Chunk, float]]:
        hits = self.store.search(self.embed_query(question), limit)
        return [(chunk, similarity) for chunk, similarity in hits if similarity >= self.threshold]


class HybridRetriever:
    name = "hybrid"

    def __init__(self, *retrievers: Retriever, candidates: int = CANDIDATES):
        self.retrievers, self.candidates = retrievers, candidates

    def search(self, question: str, limit: int = 4) -> list[tuple[Chunk, float]]:
        return fuse([retriever.search(question, self.candidates) for retriever in self.retrievers], limit)


def fuse(rankings: list[list[tuple[Chunk, float]]], limit: int) -> list[tuple[Chunk, float]]:
    """Reciprocal Rank Fusion: score = sum of 1 / (60 + rank) over the lists in which the passage appears."""
    scores: dict[Chunk, float] = {}
    for ranking in rankings:
        for rank, (chunk, _) in enumerate(ranking, start=1):
            scores[chunk] = scores.get(chunk, 0.0) + 1.0 / (RRF_K + rank)
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit]
    return [(chunk, round(score, 4)) for chunk, score in ordered]
