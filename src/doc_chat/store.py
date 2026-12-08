"""The document library: the BM25 index and, optionally, the vector database, kept in step and safe for concurrent requests.

DOC_CHAT_SEARCH chooses how passages are found: bm25 (default, no extra packages), vector or hybrid
(both need the `semantic` extra; the embeddings are computed locally).
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

from .answer import Answer, ask
from .documents import Chunk, chunks
from .embeddings import Embedder, LocalEmbedder
from .retrieval import MODES, BM25Retriever, HybridRetriever, Retriever, VectorRetriever
from .search import Index


class Library:
    def __init__(self, folder: Path | None = None, search: str | None = None, embedder: Embedder | None = None):
        self.folder = Path(folder or os.environ.get("DOC_CHAT_DATA", "data"))
        self.path = self.folder / "index.json"
        self.search = (search or os.environ.get("DOC_CHAT_SEARCH", "bm25")).lower()
        if self.search not in MODES:
            raise ValueError(f"DOC_CHAT_SEARCH trebuie să fie una din: {', '.join(MODES)}")
        self._lock = threading.Lock()
        self.index = Index.load(self.path)
        self.vectors = None
        if self.search != "bm25":
            from .vectors import VectorStore

            self.embedder = embedder or LocalEmbedder()
            dimensions = len(self.embedder.embed(["dimensiune"])[0])
            self.vectors = VectorStore(self.folder / "vectors.sqlite3", self.embedder.name, dimensions)
            if len(self.vectors) != len(self.index.chunks):  # new model, or an index made before vectors existed
                self.vectors.clear()
                self._embed(self.index.chunks)

    def _embed(self, new: list[Chunk]) -> None:
        if self.vectors is not None and new:
            self.vectors.add(new, self.embedder.embed([chunk.text for chunk in new]))

    def add(self, content: bytes, filename: str) -> int:
        name = Path(filename).name
        new = chunks(content, name)
        with self._lock:
            self.index.remove(name)  # re-uploading a file replaces it
            self.index.add(new)
            if self.vectors is not None:
                self.vectors.remove(name)
                self._embed(new)
            self.index.save(self.path)
        return len(new)

    def remove(self, filename: str) -> bool:
        with self._lock:
            removed = self.index.remove(filename)
            if self.vectors is not None:
                self.vectors.remove(filename)
            self.index.save(self.path)
        return removed > 0

    def documents(self) -> dict[str, int]:
        return self.index.sources()

    def retriever(self, mode: str | None = None) -> Retriever:
        mode = mode or self.search
        bm25 = BM25Retriever(self.index)
        if mode == "bm25":
            return bm25
        if self.vectors is None:
            raise ValueError("Căutarea semantică nu este pornită (DOC_CHAT_SEARCH=hybrid sau vector).")
        vector = VectorRetriever(self.vectors, lambda question: self.embedder.embed([question])[0])
        return vector if mode == "vector" else HybridRetriever(bm25, vector)

    def similarity(self, question: str, sentences: list[str]) -> list[float]:
        vectors = self.embedder.embed([question, *sentences])
        return [sum(a * b for a, b in zip(vectors[0], vector, strict=True)) for vector in vectors[1:]]

    def ask(self, question: str, mode: str | None = None) -> Answer:
        retriever = self.retriever(mode)
        semantic = self.vectors is not None and retriever.name != "bm25"
        return ask(retriever, question, similarity=self.similarity if semantic else None)
