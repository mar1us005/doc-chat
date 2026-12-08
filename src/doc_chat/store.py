"""The document library: the index on disk plus add/remove operations, safe for concurrent requests."""
from __future__ import annotations

import os
import threading
from pathlib import Path

from .answer import Answer, ask
from .documents import chunks
from .search import Index


class Library:
    def __init__(self, folder: Path | None = None):
        self.folder = Path(folder or os.environ.get("DOC_CHAT_DATA", "data"))
        self.path = self.folder / "index.json"
        self._lock = threading.Lock()
        self.index = Index.load(self.path)

    def add(self, content: bytes, filename: str) -> int:
        name = Path(filename).name
        new = chunks(content, name)
        with self._lock:
            self.index.remove(name)  # re-uploading a file replaces it
            self.index.add(new)
            self.index.save(self.path)
        return len(new)

    def remove(self, filename: str) -> bool:
        with self._lock:
            removed = self.index.remove(filename)
            self.index.save(self.path)
        return removed > 0

    def documents(self) -> dict[str, int]:
        return self.index.sources()

    def ask(self, question: str) -> Answer:
        return ask(self.index, question)
