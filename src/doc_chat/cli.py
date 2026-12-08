"""Command line: doc-chat add samples/*.md ; doc-chat ask "Câte zile de concediu am?" """
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .documents import UnsupportedDocument
from .store import Library


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Întrebări și răspunsuri cu surse din documentele tale.")
    parser.add_argument("--data", type=Path, help="dosarul indexului (implicit ./data)")
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", help="adaugă documente")
    add.add_argument("files", nargs="+", type=Path)
    commands.add_parser("list", help="documentele din index")
    question = commands.add_parser("ask", help="pune o întrebare")
    question.add_argument("question")
    args = parser.parse_args(argv)

    library = Library(args.data)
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
    else:
        answer = library.ask(args.question)
        print(answer.text)
        for source in answer.sources:
            print(f"  [{source.number}] {source.source}, pagina {source.page}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
