"""BM25 full-text search with light normalization for Romanian (diacritics, stop words, simple suffixes)."""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .documents import Chunk

STOP_WORDS = set("""
a acea aceasta această aceste acest acestea al ale alt alta altă am ar are as asa așa au avea avem aveți ba ca că care
ce cel cea cele cei ci cine cum cu da dacă daca dar de deci decât din dintre do după dupa e ea ei el ele este eu fi
fie fiecare fost iar il îl in în îi ii la le li lor lui mai mi mie mult ne ni nici nu o or ori pe pentru pe peste
poate prin sa să se si și sunt suntem sunteți te tot toate toți tu un una unei unui unor va vă voi vom vor
""".split())
SUFFIXES = sorted(("urilor", "ilor", "elor", "ului", "ura", "uri", "ile", "ele", "ul", "le", "lor", "ii", "ea", "ei",
                   "ia", "ie", "a", "e", "i", "u"), key=len, reverse=True)


def normalize(word: str) -> str:
    word = unicodedata.normalize("NFKD", word.lower())
    return "".join(c for c in word if not unicodedata.combining(c))


_STOP = {normalize(word) for word in STOP_WORDS}


def stem(word: str) -> str:
    for suffix in SUFFIXES:
        if len(word) - len(suffix) >= 4 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def tokens(text: str) -> list[str]:
    words = re.findall(r"\w+", normalize(text))
    return [stem(word) for word in words if word not in _STOP and len(word) > 1]


class Index:
    """In-memory BM25 index, saved as JSON next to the data."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.chunks: list[Chunk] = []
        self._terms: list[Counter] = []

    def add(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            self.chunks.append(chunk)
            self._terms.append(Counter(tokens(chunk.text)))

    def remove(self, source: str) -> int:
        keep = [i for i, chunk in enumerate(self.chunks) if chunk.source != source]
        removed = len(self.chunks) - len(keep)
        self.chunks = [self.chunks[i] for i in keep]
        self._terms = [self._terms[i] for i in keep]
        return removed

    def sources(self) -> dict[str, int]:
        return dict(Counter(chunk.source for chunk in self.chunks))

    def search(self, query: str, limit: int = 4) -> list[tuple[Chunk, float]]:
        words = tokens(query)
        if not words or not self.chunks:
            return []
        count = len(self.chunks)
        average = sum(sum(t.values()) for t in self._terms) / count
        idf = {}
        for word in set(words):
            documents = sum(1 for terms in self._terms if word in terms)
            idf[word] = math.log(1 + (count - documents + 0.5) / (documents + 0.5))
        scores = []
        for chunk, terms in zip(self.chunks, self._terms, strict=True):
            length = sum(terms.values())
            score = 0.0
            for word, weight in idf.items():
                frequency = terms.get(word, 0)
                if not frequency:
                    continue
                score += weight * frequency * (self.k1 + 1) / (frequency + self.k1 * (1 - self.b + self.b * length / average))
            if score > 0:
                scores.append((chunk, score))
        return sorted(scores, key=lambda item: item[1], reverse=True)[:limit]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([asdict(chunk) for chunk in self.chunks], ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Index:
        index = cls()
        if path.exists():
            index.add([Chunk(**item) for item in json.loads(path.read_text(encoding="utf-8"))])
        return index
