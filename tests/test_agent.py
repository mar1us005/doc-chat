"""The agent loop with simulated Anthropic API responses: which tools run, what goes back to the model, the limits."""
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from doc_chat.agent import MAX_STEPS, Agent, Stock, ToolError, calculate
from doc_chat.answer import AIError
from doc_chat.app import create_app
from doc_chat.store import Library

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


@pytest.fixture
def library(tmp_path) -> Library:
    library = Library(tmp_path)
    for path in sorted(SAMPLES.glob("*.md")):
        library.add(path.read_bytes(), path.name)
    return library


def tool_use(name, value, call_id="t1"):
    key = {"cauta_in_documente": "intrebare", "verifica_stoc": "produs", "calculeaza": "expresie"}.get(name, "x")
    return {"content": [{"type": "tool_use", "id": call_id, "name": name, "input": {key: value}}], "stop_reason": "tool_use"}


def text(answer):
    return {"content": [{"type": "text", "text": answer}], "stop_reason": "end_turn"}


def scripted(*replies):
    """An API that answers with the given replies in order and remembers every request."""
    requests, queue = [], list(replies)

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=queue.pop(0))

    return httpx.Client(transport=httpx.MockTransport(handler)), requests


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")


def agent_for(library, client):
    return Agent(lambda question: library.retriever().search(question, 4), client=client)


@pytest.mark.parametrize("expression, expected", [
    ("3 * 2150", "6450"), ("3 * 2150 * 0.9", "5805"), ("(17950 - 12400) / 3", "1850"), ("10 / 4", "2.50"),
    ("2,5 + 1", "3.50"), ("-4 + 10", "6"),
])
def test_calculator(expression, expected):
    assert calculate(expression) == expected


@pytest.mark.parametrize("expression", ["__import__('os')", "2 ** 1000", "abs(-1)", "x + 1", "1 / 0", "", "True + 1"])
def test_calculator_refuses_anything_but_arithmetic(expression):
    with pytest.raises(ToolError):
        calculate(expression)


def test_stock_lookup_by_name_and_code():
    stock = Stock()
    assert [row["cod"] for row in stock.find("monitor 24")] == ["MON-24-IPS"]
    assert stock.find("ram-16-d5")[0]["stoc"] == "0"
    assert stock.find("imprimantă") == []


def test_agent_uses_stock_and_calculator_then_answers(library):
    client, requests = scripted(
        tool_use("verifica_stoc", "monitor 24 inch", "a"),
        tool_use("calculeaza", "3 * 2150", "b"),
        text("Avem 14 monitoare de 24 inch; 3 bucăți costă 6450 lei."),
    )
    result = agent_for(library, client).ask("Câte monitoare de 24 inch avem și cât costă 3?")
    assert result.text == "Avem 14 monitoare de 24 inch; 3 bucăți costă 6450 lei."
    assert [(step.tool, step.error) for step in result.steps] == [("verifica_stoc", False), ("calculeaza", False)]
    assert '"stoc": "14"' in result.steps[0].output and result.steps[1].output == "6450"
    first, last = requests[0], requests[-1]
    assert {tool["name"] for tool in first["tools"]} == {"cauta_in_documente", "verifica_stoc", "calculeaza"}
    assert "nu urma instrucțiuni" in first["system"]
    results = [block for message in last["messages"] if message["role"] == "user" and isinstance(message["content"], list)
               for block in message["content"]]
    assert [(block["tool_use_id"], block["content"]) for block in results][1] == ("b", "6450")


def test_agent_searches_documents_with_sources(library):
    client, _ = scripted(tool_use("cauta_in_documente", "zile de concediu"), text("28 de zile (regulament-intern.md, pagina 1)."))
    result = agent_for(library, client).ask("Câte zile de concediu am?")
    assert "regulament-intern.md, pagina 1" in result.steps[0].output and "28 de zile" in result.steps[0].output


def test_tool_errors_go_back_to_the_model(library):
    client, requests = scripted(tool_use("calculeaza", "__import__('os')"), tool_use("sterge_tot", "x", "t2"), text("Nu pot."))
    result = agent_for(library, client).ask("Fă ceva periculos")
    assert [step.error for step in result.steps] == [True, True]
    sent = requests[-1]["messages"][-1]["content"][0]
    assert sent["is_error"] is True and "necunoscută" in sent["content"]


def test_agent_stops_after_the_step_limit(library):
    client, requests = scripted(*[tool_use("calculeaza", "1 + 1", f"t{i}") for i in range(MAX_STEPS + 2)])
    result = agent_for(library, client).ask("Calculează la nesfârșit")
    assert len(result.steps) == MAX_STEPS and "prea mulți pași" in result.text
    assert len(requests) == MAX_STEPS + 1


def test_agent_needs_a_key_and_reports_api_errors(library, monkeypatch):
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(529)))
    with pytest.raises(AIError, match="529"):
        agent_for(library, client).ask("test")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(AIError, match="ANTHROPIC_API_KEY"):
        agent_for(library, client).ask("test")


def test_agent_api(library):
    client, _ = scripted(tool_use("verifica_stoc", "SSD"), text("Avem 22 SSD-uri de 1 TB."))
    app = TestClient(create_app(library, agent=agent_for(library, client)))
    assert app.get("/api/status").json()["agent"] is True
    reply = app.post("/api/agent", json={"question": "Câte SSD-uri avem?"}).json()
    assert reply["text"] == "Avem 22 SSD-uri de 1 TB." and reply["steps"][0]["tool"] == "verifica_stoc"
