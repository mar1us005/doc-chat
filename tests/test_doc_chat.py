import json
from io import BytesIO
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

from doc_chat import answer as answer_module
from doc_chat.answer import NOT_FOUND, ask
from doc_chat.app import create_app
from doc_chat.cli import main
from doc_chat.documents import UnsupportedDocument, chunks, split
from doc_chat.search import tokens
from doc_chat.store import Library

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def library(tmp_path) -> Library:
    library = Library(tmp_path)
    for path in sorted(SAMPLES.glob("*.md")):
        library.add(path.read_bytes(), path.name)
    return library


def pdf(pages: list[str]) -> bytes:
    buffer = BytesIO()
    page = canvas.Canvas(buffer)
    for text in pages:
        page.drawString(40, 800, text)
        page.showPage()
    page.save()
    return buffer.getvalue()


def test_tokens_ignore_diacritics_stop_words_and_plural_forms():
    assert tokens("Câte zile de concediu am?") == tokens("cate zile concediu")
    assert "si" not in tokens("garanția și livrarea")
    assert tokens("garanția") == tokens("garantie")


@pytest.mark.parametrize("question, expected", [
    ("Câte zile de concediu am?", "28 de zile"),
    ("Cât durează garanția la mouse?", "12 luni"),
    ("În cât timp primesc banii înapoi la retur?", "14 zile de la primirea produsului"),
    ("Pot să lucrez de acasă?", "două zile pe săptămână"),
    ("Livrarea e gratuită?", "peste 1.000 de lei"),
])
def test_answers_come_from_the_right_passage(library, question, expected):
    result = library.ask(question)
    assert result.mode == "extractive"
    assert expected in result.text
    assert "[1]" in result.text and result.sources[0].number == 1


def test_unrelated_question_is_not_answered(library):
    result = library.ask("Care este capitala Franței?")
    assert (result.text, result.mode, result.sources) == (NOT_FOUND, "none", [])


def test_sources_point_to_the_pdf_page(tmp_path):
    library = Library(tmp_path)
    library.add(pdf(["Introducere generala despre firma.", "Termenul de plata al facturilor este de 30 de zile."]), "contract.pdf")
    result = library.ask("Care este termenul de plata al facturilor?")
    assert (result.sources[0].source, result.sources[0].page) == ("contract.pdf", 2)


def test_long_text_is_split_with_overlap_and_kept_under_the_limit():
    text = " ".join(f"Propoziția numărul {i} vorbește despre stoc." for i in range(200))
    pieces = split(text)
    assert len(pieces) > 5 and all(len(piece) <= 1000 for piece in pieces)
    assert pieces[1].split()[0] in pieces[0]  # the next chunk starts with text from the end of the previous one


def test_index_survives_restart_and_reupload_replaces(tmp_path, library):
    again = Library(library.folder)
    assert again.documents() == library.documents()
    count = again.add(b"Document nou despre inventar.", "regulament-intern.md")
    assert again.documents()["regulament-intern.md"] == count == 1
    assert again.remove("regulament-intern.md") and not again.remove("regulament-intern.md")


def test_unsupported_and_empty_files_are_refused():
    with pytest.raises(UnsupportedDocument, match="acceptate"):
        chunks(b"x", "poza.png")
    with pytest.raises(UnsupportedDocument, match="nu conține text"):
        chunks(b"   ", "gol.txt")


def test_ai_answer_uses_only_retrieved_passages(library, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"content": [{"type": "text", "text": "Ai 28 de zile de concediu [1]."}]})

    result = ask(library.index, "Câte zile de concediu am?", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert (result.mode, result.text) == ("ai", "Ai 28 de zile de concediu [1].")
    prompt = seen[0]["messages"][0]["content"]
    assert "[1] (regulament-intern.md, pagina 1)" in prompt and "28 de zile" in prompt


def test_ai_error_is_reported(library, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(500)))
    with pytest.raises(answer_module.AIError, match="500"):
        ask(library.index, "Câte zile de concediu am?", client=client)


def test_web_api(library):
    client = TestClient(create_app(library))
    assert "Doc Chat" in client.get("/").text
    assert [d["name"] for d in client.get("/api/documents").json()] == sorted(path.name for path in SAMPLES.glob("*.md"))
    reply = client.post("/api/ask", json={"question": "Cât durează garanția la mouse?"}).json()
    assert "12 luni" in reply["text"] and reply["sources"][0]["source"] == "politica-retur.md"
    added = client.post("/api/documents", files=[("files", ("note.txt", b"Parcarea este in curtea din spate.", "text/plain"))])
    assert added.json() == [{"name": "note.txt", "chunks": 1}]
    assert client.post("/api/documents", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))]).status_code == 422
    assert client.delete("/api/documents/note.txt").json() == {"deleted": "note.txt"}
    assert client.delete("/api/documents/note.txt").status_code == 404
    assert client.post("/api/ask", json={"question": "a"}).status_code == 422


def test_cli(tmp_path, capsys):
    data = ["--data", str(tmp_path)]
    assert main([*data, "add", *map(str, sorted(SAMPLES.glob("*.md")))]) == 0
    assert main([*data, "ask", "Cum schimb parola?"]) == 0
    output = capsys.readouterr().out
    assert "90 de zile" in output and "[1] regulament-intern.md, pagina 1" in output
