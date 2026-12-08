"""Retrieval evaluation: does each search mode find the right passage, and does it stay quiet when there is none?

Each line of the question file is JSON: {"question": ..., "expected": phrase from the right passage or null, "kind": ...}.
Metrics, per mode:
- hit@1, hit@3: share of answerable questions whose right passage is first / in the first three
- MRR: mean of 1/rank of the right passage (0 when it is missing)
- refusals: share of unanswerable questions for which nothing passed the relevance threshold
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .retrieval import Retriever


@dataclass
class Report:
    mode: str
    answerable: int = 0
    unanswerable: int = 0
    hit1: int = 0
    hit3: int = 0
    reciprocal: float = 0.0
    refused: int = 0
    misses: list[str] = field(default_factory=list)
    details: list[dict] = field(default_factory=list)

    def row(self) -> dict:
        share = lambda part, whole: round(part / whole, 3) if whole else 0.0  # noqa: E731
        return {"mode": self.mode, "hit@1": share(self.hit1, self.answerable), "hit@3": share(self.hit3, self.answerable),
                "mrr": share(self.reciprocal, self.answerable), "refusals": share(self.refused, self.unanswerable)}


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(retriever: Retriever, questions: list[dict], limit: int = 3) -> Report:
    report = Report(retriever.name)
    for item in questions:
        hits = retriever.search(item["question"], limit)
        report.details.append({"question": item["question"], "kind": item.get("kind", ""),
                               "top": [round(score, 3) for _, score in hits]})
        if item.get("expected") is None:
            report.unanswerable += 1
            report.refused += not hits
            if hits:
                report.misses.append(f"răspuns la o întrebare fără răspuns: {item['question']}")
            continue
        report.answerable += 1
        rank = next((i for i, (chunk, _) in enumerate(hits, start=1) if item["expected"] in chunk.text), None)
        report.details[-1]["rank"] = rank
        if rank is None:
            report.misses.append(f"negăsit: {item['question']}")
            continue
        report.hit1 += rank == 1
        report.hit3 += rank <= 3
        report.reciprocal += 1 / rank
    return report


def table(reports: list[Report]) -> str:
    lines = ["| căutare | hit@1 | hit@3 | MRR | refuzuri corecte |", "|---|---|---|---|---|"]
    for report in reports:
        row = report.row()
        lines.append(f"| {row['mode']} | {row['hit@1']:.0%} | {row['hit@3']:.0%} | {row['mrr']:.2f} | {row['refusals']:.0%} |")
    return "\n".join(lines)
