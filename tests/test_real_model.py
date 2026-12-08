"""Quality checks with the real multilingual embedding model. They need the model download, so they run only when
DOC_CHAT_REAL_MODEL=1 (in CI); locally they are skipped."""
import os
from pathlib import Path

import pytest

if os.environ.get("DOC_CHAT_REAL_MODEL") != "1":
    pytest.skip("modelul real rulează doar cu DOC_CHAT_REAL_MODEL=1", allow_module_level=True)

from doc_chat.evaluate import evaluate, load  # noqa: E402
from doc_chat.store import Library  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def library(tmp_path_factory) -> Library:
    library = Library(tmp_path_factory.mktemp("data"), "hybrid")
    for path in sorted((ROOT / "samples").glob("*.md")):
        library.add(path.read_bytes(), path.name)
    return library


@pytest.mark.parametrize("question, expected", [
    ("Ce fac dacă sunt bolnav și nu pot veni la serviciu?", "Concediul medical"),
    ("Câți bani primesc pe zi când sunt trimis cu serviciul în alt oraș?", "Diurna"),
])
def test_paraphrases_missed_by_bm25_are_found_by_meaning(library, question, expected):
    assert not any(expected in chunk.text for chunk, _ in library.retriever("bm25").search(question, 3))
    assert any(expected in chunk.text for chunk, _ in library.retriever("hybrid").search(question, 3))


def test_hybrid_is_at_least_as_good_as_bm25_and_still_refuses(library):
    questions = load(ROOT / "eval" / "questions.jsonl")
    bm25 = evaluate(library.retriever("bm25"), questions).row()
    hybrid = evaluate(library.retriever("hybrid"), questions).row()
    assert hybrid["hit@3"] >= bm25["hit@3"] and hybrid["mrr"] >= bm25["mrr"]
    assert hybrid["refusals"] >= 0.75


@pytest.mark.parametrize("question, expected", [
    ("Ce fac dacă sunt bolnav și nu pot veni la serviciu?", "Concediul medical se anunță"),
    ("Cât durează garanția la mouse?", "12 luni"),
    ("Câte zile de concediu am?", "28 de zile"),
])
def test_extractive_answer_picks_the_sentence_closest_in_meaning(library, question, expected):
    assert expected in library.ask(question).text
