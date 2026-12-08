"""Answers built only from the retrieved passages, always with their sources.

With ANTHROPIC_API_KEY set, Claude writes the answer from the passages and cites them as [1], [2]. Without a key,
the answer is extractive: the sentences from the passages that best match the question. Either way, if nothing
relevant is found, the answer says so instead of guessing.
"""
from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

from .documents import Chunk
from .retrieval import BM25Retriever, Retriever
from .search import Index, tokens

API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = "claude-haiku-5-5"
NOT_FOUND = "Nu am găsit răspunsul în documentele încărcate."

PROMPT = """Răspunde la întrebare folosind DOAR fragmentele de mai jos. Citează fiecare afirmație cu numărul
fragmentului, de forma [1]. Dacă fragmentele nu conțin răspunsul, scrie exact: "{not_found}"
Răspunde scurt, în limba întrebării.

{context}

Întrebare: {question}"""


class AIError(RuntimeError):
    pass


@dataclass
class Source:
    number: int
    source: str
    page: int
    excerpt: str
    score: float


@dataclass
class Answer:
    text: str
    mode: str  # "ai", "extractive" or "none"
    sources: list[Source] = field(default_factory=list)
    search: str = "bm25"  # how the passages were found: bm25, vector or hybrid


def ask(retriever: Retriever | Index, question: str, limit: int = 4, client: httpx.Client | None = None,
        similarity: Callable[[str, list[str]], list[float]] | None = None) -> Answer:
    if isinstance(retriever, Index):
        retriever = BM25Retriever(retriever)
    hits = retriever.search(question, limit)
    if not hits:
        return Answer(NOT_FOUND, "none", search=retriever.name)
    sources = [Source(i, chunk.source, chunk.page, chunk.text[:400], round(score, 4))
               for i, (chunk, score) in enumerate(hits, start=1)]
    passages = [chunk for chunk, _ in hits]
    if os.environ.get("ANTHROPIC_API_KEY"):
        return Answer(_ai_answer(question, passages, client), "ai", sources, retriever.name)
    if similarity is not None:
        return Answer(_by_meaning(question, passages, similarity), "extractive", sources, retriever.name)
    return Answer(_extractive(question, passages), "extractive", sources, retriever.name)


def _sentences(chunk: Chunk) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n", chunk.text)
    return [part.strip() for part in parts if part.strip() and not part.lstrip().startswith("#")]


def _by_meaning(question: str, chunks: list[Chunk], similarity, sentences: int = 2) -> str:
    """With embeddings available, pick the sentences closest in meaning to the question, not the ones sharing words."""
    candidates = [(number, position, sentence) for number, chunk in enumerate(chunks, start=1)
                  for position, sentence in enumerate(_sentences(chunk))]
    if not candidates:
        return NOT_FOUND
    scores = similarity(question, [sentence for *_, sentence in candidates])
    best = sorted(zip(scores, candidates, strict=True), key=lambda item: item[0], reverse=True)
    chosen = [best[0]] + [item for item in best[1:sentences] if item[0] >= best[0][0] - 0.1]
    chosen.sort(key=lambda item: (item[1][0], item[1][1]))
    return " ".join(f"{sentence} [{number}]" for _, (number, _, sentence) in chosen)


def _extractive(question: str, chunks: list[Chunk], sentences: int = 3) -> str:
    wanted = set(tokens(question))
    scored = []
    for number, chunk in enumerate(chunks, start=1):
        for position, sentence in enumerate(re.split(r"(?<=[.!?])\s+|\n", chunk.text)):
            if sentence.lstrip().startswith("#"):
                continue  # headings are context, not answers
            overlap = len(wanted & set(tokens(sentence)))
            if overlap:
                scored.append((overlap, -number, -position, sentence.strip(), number))
    if not scored:
        # found by meaning, not by shared words (vector search): quote the start of the closest passage
        opening = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", chunks[0].text) if s.strip() and not s.lstrip().startswith("#")]
        return " ".join(opening[:2]) + " [1]" if opening else NOT_FOUND
    strongest = max(item[0] for item in scored)
    relevant = [item for item in scored if item[0] * 2 > strongest]  # drop sentences that share a single stray word
    best = sorted(relevant, reverse=True)[:sentences]
    best.sort(key=lambda item: (-item[1], -item[2]))
    return " ".join(f"{sentence} [{number}]" for *_, sentence, number in best) or NOT_FOUND


def _ai_answer(question: str, chunks: list[Chunk], client: httpx.Client | None) -> str:
    context = "\n\n".join(f"[{i}] ({chunk.source}, pagina {chunk.page})\n{chunk.text}" for i, chunk in enumerate(chunks, 1))
    body = {
        "model": os.environ.get("AI_MODEL", DEFAULT_MODEL),
        "max_tokens": 800,
        "messages": [{"role": "user", "content": PROMPT.format(not_found=NOT_FOUND, context=context, question=question)}],
    }
    headers = {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}
    http = client or httpx.Client(timeout=60)
    try:
        response = http.post(API_URL, json=body, headers=headers)
    except httpx.HTTPError as error:
        raise AIError(f"Serviciul AI nu răspunde: {error}") from error
    if response.status_code != 200:
        raise AIError(f"Serviciul AI a răspuns cu {response.status_code}.")
    text = "".join(part.get("text", "") for part in response.json().get("content", [])).strip()
    return text or NOT_FOUND
