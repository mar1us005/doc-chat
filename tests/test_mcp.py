"""The MCP server, in-process and as a real stdio subprocess, the way Claude Desktop or Claude Code start it."""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp import Client, StdioServerParameters  # noqa: E402

from doc_chat.mcp_server import create_server  # noqa: E402
from doc_chat.store import Library  # noqa: E402

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def library(tmp_path) -> Library:
    library = Library(tmp_path)
    for path in sorted(SAMPLES.glob("*.md")):
        library.add(path.read_bytes(), path.name)
    return library


def text(result) -> str:
    return "".join(part.text for part in result.content)


@pytest.mark.anyio
async def test_tools_are_listed_as_read_only(library):
    async with Client(create_server(library)) as client:
        tools = (await client.list_tools()).tools
    assert {tool.name for tool in tools} == {"cauta_in_documente", "verifica_stoc", "calculeaza"}
    assert all(tool.annotations.read_only_hint and not tool.annotations.destructive_hint for tool in tools)


@pytest.mark.anyio
async def test_tools_answer(library):
    async with Client(create_server(library)) as client:
        found = await client.call_tool("cauta_in_documente", {"intrebare": "zile de concediu"})
        stock = await client.call_tool("verifica_stoc", {"produs": "monitor 24"})
        total = await client.call_tool("calculeaza", {"expresie": "3 * 2150 * 0.9"})
    assert "28 de zile" in text(found) and "[regulament-intern.md, pagina 1]" in text(found)
    assert json.loads(text(stock))[0]["cod"] == "MON-24-IPS"
    assert text(total) == "5805"


@pytest.mark.anyio
async def test_refused_input_is_a_readable_tool_error(library):
    async with Client(create_server(library)) as client:
        result = await client.call_tool("calculeaza", {"expresie": "__import__('os')"})
    assert result.is_error and "Sunt permise doar numere" in text(result)


@pytest.mark.anyio
async def test_document_list_resource(library):
    async with Client(create_server(library)) as client:
        contents = (await client.read_resource("documente://lista")).contents
    assert json.loads(contents[0].text)["regulament-intern.md"] > 0


@pytest.mark.anyio
async def test_stdio_server_started_like_an_mcp_client_does(library):
    command = StdioServerParameters(command=sys.executable, args=["-m", "doc_chat.cli", "--data", str(library.folder), "mcp"])
    async with Client(command) as client:
        result = await client.call_tool("cauta_in_documente", {"intrebare": "Cât durează garanția la mouse?"})
    assert "12 luni" in text(result)
