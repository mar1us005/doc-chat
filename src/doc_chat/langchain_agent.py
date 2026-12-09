"""The same agent built with LangChain (create_agent, on LangGraph) instead of the hand-written loop in agent.py.

Same tools, same system prompt, same step limit, same answer format, so the two can be compared side by side:
`doc-chat agent --framework langchain "..."` or DOC_CHAT_AGENT=langchain for the web app.
Needs the `langchain` extra: pip install -e ".[langchain]"
"""
from __future__ import annotations

import os

from .agent import MAX_OUTPUT, MAX_STEPS, SYSTEM, Agent, AgentAnswer, Step, ToolError
from .answer import DEFAULT_MODEL, AIError


def build_tools(toolbox: Agent) -> list:
    from langchain_core.tools import tool

    def run(name: str, arguments: dict) -> str:
        try:
            return toolbox.run_tool(name, arguments)[:MAX_OUTPUT]
        except ToolError as problem:
            return f"Eroare: {problem}"

    @tool
    def cauta_in_documente(intrebare: str) -> str:
        """Caută în documentele firmei (regulamente, politici, proceduri) și întoarce fragmentele relevante cu sursa."""
        return run("cauta_in_documente", {"intrebare": intrebare})

    @tool
    def verifica_stoc(produs: str) -> str:
        """Caută un produs în stoc după denumire sau cod. Întoarce codul, denumirea, cantitatea și prețul."""
        return run("verifica_stoc", {"produs": produs})

    @tool
    def calculeaza(expresie: str) -> str:
        """Calculează o expresie aritmetică cu + - * / ( ) și numere zecimale, de exemplu 3 * 2150 * 0.9."""
        return run("calculeaza", {"expresie": expresie})

    return [cauta_in_documente, verifica_stoc, calculeaza]


class LangChainAgent:
    def __init__(self, toolbox: Agent, model=None):
        self.toolbox, self.model = toolbox, model

    def _model(self):
        if self.model is not None:
            return self.model
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise AIError("Agentul are nevoie de ANTHROPIC_API_KEY.")
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=os.environ.get("AI_MODEL", DEFAULT_MODEL), max_tokens=1200, timeout=60)

    def ask(self, question: str) -> AgentAnswer:
        from langchain.agents import create_agent
        from langchain_core.messages import AIMessage, ToolMessage
        from langgraph.errors import GraphRecursionError

        graph = create_agent(self._model(), build_tools(self.toolbox), system_prompt=SYSTEM)
        try:
            # each tool round is two graph steps (model, tools), plus the final model call
            state = graph.invoke({"messages": [{"role": "user", "content": question}]},
                                 {"recursion_limit": 2 * MAX_STEPS + 1})
        except GraphRecursionError:
            return AgentAnswer("M-am oprit: întrebarea cere prea mulți pași. Reformuleaz-o mai simplu.")
        except Exception as error:  # the provider SDK raises its own types (network, rate limit, auth)
            raise AIError(f"Serviciul AI nu a răspuns: {error}") from error
        messages = state["messages"]
        calls = {call["id"]: call for message in messages if isinstance(message, AIMessage) for call in message.tool_calls}
        steps = []
        for message in messages:
            if isinstance(message, ToolMessage):
                call = calls.get(message.tool_call_id, {})
                output = str(message.content)
                steps.append(Step(call.get("name", message.name or ""), call.get("args", {}), output,
                                  output.startswith("Eroare:")))
        final = messages[-1]
        text = final.text if isinstance(final, AIMessage) else ""
        return AgentAnswer(text.strip() or "Nu am un răspuns.", steps)
