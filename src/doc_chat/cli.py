"""Command line: doc-chat add samples/*.md ; doc-chat ask "Câte zile de concediu am?" """
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .agent import Agent
from .answer import AIError
from .documents import UnsupportedDocument
from .evaluate import evaluate, load, table
from .retrieval import MODES
from .speech import Speaker, SpeechUnavailable, Transcriber
from .store import Library


def _evaluate(args) -> int:
    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    unknown = sorted(set(modes) - set(MODES))
    if unknown:
        print(f"moduri necunoscute: {', '.join(unknown)}", file=sys.stderr)
        return 2
    library = Library(args.data, "hybrid" if set(modes) - {"bm25"} else "bm25")
    reports = [evaluate(library.retriever(mode), load(args.questions)) for mode in modes]
    if args.json:
        print(json.dumps([{**report.row(), "misses": report.misses, "details": report.details} for report in reports],
                         ensure_ascii=False, indent=2))
    else:
        print(table(reports))
        for report in reports:
            for miss in report.misses:
                print(f"  {report.mode}: {miss}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Întrebări și răspunsuri cu surse din documentele tale.")
    parser.add_argument("--data", type=Path, help="dosarul indexului (implicit ./data)")
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", help="adaugă documente")
    add.add_argument("files", nargs="+", type=Path)
    commands.add_parser("list", help="documentele din index")
    question = commands.add_parser("ask", help="pune o întrebare")
    question.add_argument("question")
    question.add_argument("--search", choices=MODES, help="bm25, vector sau hybrid (implicit: DOC_CHAT_SEARCH)")
    helper = commands.add_parser("agent", help="întreabă agentul AI (documente, stoc, calcule)")
    helper.add_argument("question")
    helper.add_argument("--framework", choices=("own", "langchain"), default=os.environ.get("DOC_CHAT_AGENT", "own"),
                        help="bucla scrisă de la zero (own) sau LangChain")
    commands.add_parser("mcp", help="pornește serverul MCP (stdio) pentru Claude Desktop, Claude Code, Cursor")
    listen = commands.add_parser("transcribe", help="transformă o înregistrare audio în text, local")
    listen.add_argument("audio", type=Path)
    say = commands.add_parser("speak", help="citește un text cu vocea sintetizată, local, într-un fișier WAV")
    say.add_argument("text")
    say.add_argument("-o", "--output", type=Path, default=Path("raspuns.wav"))
    evaluation = commands.add_parser("eval", help="măsoară cât de bine găsește fiecare mod pasajul corect")
    evaluation.add_argument("questions", type=Path, help="fișier JSONL cu întrebări și pasajul așteptat")
    evaluation.add_argument("--modes", default="bm25", help="de ex. bm25,vector,hybrid")
    evaluation.add_argument("--json", action="store_true", help="rezultatul ca JSON")
    args = parser.parse_args(argv)

    if args.command == "eval":
        return _evaluate(args)
    if args.command == "speak":
        try:
            args.output.write_bytes(Speaker().speak(args.text))
        except (OSError, ValueError, SpeechUnavailable) as error:
            print(error, file=sys.stderr)
            return 2
        print(args.output)
        return 0
    if args.command == "transcribe":
        try:
            print(Transcriber().transcribe(args.audio.read_bytes()))
        except (OSError, ValueError, SpeechUnavailable) as error:
            print(error, file=sys.stderr)
            return 2
        return 0
    library = Library(args.data, getattr(args, "search", None))
    if args.command == "add":
        for path in args.files:
            try:
                print(f"{path.name}: {library.add(path.read_bytes(), path.name)} fragmente")
            except (OSError, UnsupportedDocument) as error:
                print(error, file=sys.stderr)
                return 2
    elif args.command == "list":
        for name, count in sorted(library.documents().items()):
            print(f"{name}\t{count} fragmente")
    elif args.command == "mcp":
        from .mcp_server import create_server

        create_server(library).run("stdio")
    elif args.command == "agent":
        toolbox = Agent(lambda question: library.retriever().search(question, 4))
        try:
            if args.framework == "langchain":
                from .langchain_agent import LangChainAgent

                result = LangChainAgent(toolbox).ask(args.question)
            else:
                result = toolbox.ask(args.question)
        except AIError as error:
            print(error, file=sys.stderr)
            return 2
        for step in result.steps:
            print(f"  → {step.tool}({json.dumps(step.input, ensure_ascii=False)})")
        print(result.text)
    else:
        answer = library.ask(args.question, args.search)
        print(answer.text)
        for source in answer.sources:
            print(f"  [{source.number}] {source.source}, pagina {source.page}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
