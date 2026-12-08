"""Vector database and hybrid search, with a small deterministic embedder instead of the real model.

The fake embedder hashes word stems into 64 dimensions: texts that share words get similar vectors. That is enough to
check the plumbing (storage, sync, removal, fusion, thresholds); the quality of the real model is measured by
tests/test_real_model.py and by `doc-chat eval` in CI.
"""
import hashlib
from pathlib import Path

import pytest

pytest.importorskip("sqlite_vec")

from fastapi.testclient import TestClient  # noqa: E402

from doc_chat.app import create_app  # noqa: E402
from doc_chat.documents import Chunk  # noqa: E402
from doc_chat.embeddings import unit  # noqa: E402
from doc_chat.evaluate import evaluate, load  # noqa: E402
from doc_chat.retrieval import fuse  # noqa: E402
from doc_chat.search import tokens  # noqa: E402
from doc_chat.store import Library  # noqa: E402
from doc_chat.vectors import VectorStore  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"


class HashEmbedder:
    def __init__(self, name="hash-64", dimensions=64):
        self.name, self.dimensions, self.calls = name, dimensions, 0

    def embed(self, texts):
        self.calls += len(texts)
        vectors = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for word in tokens(text):
                vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimensions] += 1.0
            vectors.append(unit(vector))
        return vectors


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def hybrid(tmp_path) -> Library:
    library = Library(tmp_path, "hybrid", HashEmbedder())
    for path in sorted(SAMPLES.glob("*.md")):
        library.add(path.read_bytes(), path.name)
    return library


def test_vector_store_finds_nearest_and_forgets_removed_documents(tmp_path):
    embedder = HashEmbedder()
    store = VectorStore(tmp_path / "v.sqlite3", embedder.name, embedder.dimensions)
    parts = [Chunk("a.md", 1, "garanția la monitor este de 24 de luni"), Chunk("b.md", 1, "diurna este de 150 de lei pe zi")]
    store.add(parts, embedder.embed([p.text for p in parts]))
    best, similarity = store.search(embedder.embed(["garanția monitorului"])[0], 1)[0]
    assert best == parts[0] and 0 < similarity <= 1
    assert store.remove("a.md") == 1 and len(store) == 1
    assert store.search(embedder.embed(["garanția monitorului"])[0], 5)[0][0] == parts[1]


def test_changing_the_model_empties_the_store(tmp_path):
    first = VectorStore(tmp_path / "v.sqlite3", "model-a", 64)
    first.add([Chunk("a.md", 1, "text")], HashEmbedder().embed(["text"]))
    first.close()
    assert len(VectorStore(tmp_path / "v.sqlite3", "model-b", 32)) == 0


def test_existing_bm25_index_is_embedded_when_semantic_search_is_turned_on(tmp_path):
    plain = Library(tmp_path, "bm25")
    plain.add((SAMPLES / "regulament-intern.md").read_bytes(), "regulament-intern.md")
    embedder = HashEmbedder()
    semantic = Library(tmp_path, "hybrid", embedder)
    assert len(semantic.vectors) == len(semantic.index.chunks) > 0
    calls = embedder.calls
    Library(tmp_path, "hybrid", embedder)  # already in step: nothing is embedded again, except the probe
    assert embedder.calls == calls + 1


def test_vectors_follow_uploads_replacements_and_deletes(hybrid):
    assert len(hybrid.vectors) == len(hybrid.index.chunks)
    hybrid.add(b"Parcarea este in curtea din spate.", "regulament-intern.md")
    assert len(hybrid.vectors) == len(hybrid.index.chunks)
    hybrid.remove("regulament-intern.md")
    found = hybrid.vectors.search(HashEmbedder().embed(["parcarea"])[0], 50)
    assert "regulament-intern.md" not in {chunk.source for chunk, _ in found}


def test_fusion_rewards_passages_found_by_both_methods():
    a, b, c = (Chunk("x.md", 1, letter) for letter in "abc")
    fused = fuse([[(a, 9.0), (b, 5.0)], [(b, 0.9), (c, 0.8)]], 3)
    assert [chunk for chunk, _ in fused] == [b, a, c]


@pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid"])
def test_every_mode_answers_with_sources_and_names_itself(hybrid, mode):
    result = hybrid.ask("Câte zile de concediu am?", mode)
    assert result.search == mode and result.sources
    assert any("28 de zile" in source.excerpt for source in result.sources)


def test_unrelated_question_is_refused_by_hybrid_search(hybrid):
    assert hybrid.ask("Care este capitala Franței?").mode == "none"


def test_evaluation_report(hybrid):
    questions = load(ROOT / "eval" / "questions.jsonl")
    report = evaluate(hybrid.retriever("bm25"), questions)
    row = report.row()
    assert report.answerable + report.unanswerable == len(questions)
    assert 0.5 <= row["hit@3"] <= 1 and row["refusals"] == 1.0


def test_api_reports_the_search_mode(hybrid):
    reply = TestClient(create_app(hybrid)).post("/api/ask", json={"question": "Cât durează garanția la mouse?"}).json()
    assert reply["search"] == "hybrid" and reply["sources"][0]["source"] == "politica-retur.md"
    assert reply["text"].endswith("]")  # sentences picked by meaning still carry their citation


def test_unknown_mode_is_refused(tmp_path):
    with pytest.raises(ValueError, match="DOC_CHAT_SEARCH"):
        Library(tmp_path, "magic")
