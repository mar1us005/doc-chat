"""The LangChain version of the agent, driven by a scripted chat model (no API key, no network)."""
from pathlib import Path

import pytest

pytest.importorskip("langchain")

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

from doc_chat.agent import MAX_STEPS, Agent  # noqa: E402
from doc_chat.answer import AIError  # noqa: E402
from doc_chat.langchain_agent import LangChainAgent, build_tools  # noqa: E402
from doc_chat.store import Library  # noqa: E402

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


class ScriptedModel(GenericFakeChatModel):
    """Replies with the given messages in order; accepts tools like a real chat model."""

    def bind_tools(self, tools, **kwargs):
        self.__dict__["bound"] = [tool.name for tool in tools]
        return self


def call(name, args, call_id):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


@pytest.fixture
def toolbox(tmp_path) -> Agent:
    library = Library(tmp_path)
    for path in sorted(SAMPLES.glob("*.md")):
        library.add(path.read_bytes(), path.name)
    return Agent(lambda question: library.retriever().search(question, 4))


def test_same_three_tools_as_the_own_agent(toolbox):
    assert [tool.name for tool in build_tools(toolbox)] == ["cauta_in_documente", "verifica_stoc", "calculeaza"]


def test_langchain_agent_uses_stock_and_calculator(toolbox):
    model = ScriptedModel(messages=iter([
        call("verifica_stoc", {"produs": "monitor 24 inch"}, "a"),
        call("calculeaza", {"expresie": "3 * 2150"}, "b"),
        AIMessage(content="Avem 14 monitoare; 3 costă 6450 lei."),
    ]))
    result = LangChainAgent(toolbox, model).ask("Câte monitoare de 24 inch avem și cât costă 3?")
    assert result.text == "Avem 14 monitoare; 3 costă 6450 lei."
    assert [(step.tool, step.output[:20]) for step in result.steps][1] == ("calculeaza", "6450")
    assert '"stoc": "14"' in result.steps[0].output
    assert model.__dict__["bound"] == ["cauta_in_documente", "verifica_stoc", "calculeaza"]


def test_tool_errors_are_reported_back(toolbox):
    model = ScriptedModel(messages=iter([call("calculeaza", {"expresie": "__import__('os')"}, "a"), AIMessage(content="Nu pot.")]))
    result = LangChainAgent(toolbox, model).ask("Fă ceva periculos")
    assert result.steps[0].error and "Sunt permise doar numere" in result.steps[0].output


def test_step_limit(toolbox):
    model = ScriptedModel(messages=iter([call("calculeaza", {"expresie": "1 + 1"}, f"t{i}") for i in range(MAX_STEPS + 5)]))
    assert "prea mulți pași" in LangChainAgent(toolbox, model).ask("La nesfârșit").text


def test_needs_a_key(toolbox, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(AIError, match="ANTHROPIC_API_KEY"):
        LangChainAgent(toolbox).ask("test")


def test_real_model_is_claude_through_langchain_anthropic(toolbox, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    model = LangChainAgent(toolbox)._model()
    assert type(model).__name__ == "ChatAnthropic" and model.max_tokens == 1200
