"""Vector database: chunks and their embeddings in SQLite, searched with the sqlite-vec extension (cosine distance).

One file (data/vectors.sqlite3) holds the text, the source and page of every chunk and its vector. If the embedding
model changes, the stored vectors no longer match, so the store notices it and starts empty (the library re-embeds).
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from .documents import Chunk


class VectorStore:
    def __init__(self, path: Path, model: str, dimensions: int):
        import sqlite_vec

        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)  # the library serializes writes with a lock
        self.db.enable_load_extension(True)
        sqlite_vec.load(self.db)
        self.db.enable_load_extension(False)
        self.db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        stored = dict(self.db.execute("SELECT key, value FROM meta"))
        if stored and (stored.get("model"), stored.get("dimensions")) != (model, str(dimensions)):
            self.db.execute("DROP TABLE IF EXISTS chunks")
            self.db.execute("DROP TABLE IF EXISTS vectors")
        self.db.execute("CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, source TEXT NOT NULL, "
                        "page INTEGER NOT NULL, text TEXT NOT NULL)")
        self.db.execute("CREATE INDEX IF NOT EXISTS chunks_source ON chunks (source)")
        self.db.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS vectors USING vec0("
                        f"embedding float[{int(dimensions)}] distance_metric=cosine)")
        self.db.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", [("model", model), ("dimensions", str(dimensions))])
        self.db.commit()

    def __len__(self) -> int:
        return self.db.execute("SELECT count(*) FROM chunks").fetchone()[0]

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        import sqlite_vec

        with self.db:
            for chunk, vector in zip(chunks, vectors, strict=True):
                row = self.db.execute("INSERT INTO chunks (source, page, text) VALUES (?, ?, ?)",
                                      (chunk.source, chunk.page, chunk.text)).lastrowid
                self.db.execute("INSERT INTO vectors (rowid, embedding) VALUES (?, ?)", (row, sqlite_vec.serialize_float32(vector)))

    def remove(self, source: str) -> int:
        with self.db:
            ids = [row for (row,) in self.db.execute("SELECT id FROM chunks WHERE source = ?", (source,))]
            self.db.executemany("DELETE FROM vectors WHERE rowid = ?", [(row,) for row in ids])
            self.db.execute("DELETE FROM chunks WHERE source = ?", (source,))
        return len(ids)

    def clear(self) -> None:
        with self.db:
            self.db.execute("DELETE FROM vectors")
            self.db.execute("DELETE FROM chunks")

    def search(self, vector: list[float], limit: int = 4) -> list[tuple[Chunk, float]]:
        """Nearest chunks with their cosine similarity (1 = same meaning, 0 = unrelated)."""
        import sqlite_vec

        if not len(self):
            return []
        rows = self.db.execute(
            "SELECT c.source, c.page, c.text, v.distance FROM vectors v JOIN chunks c ON c.id = v.rowid "
            "WHERE v.embedding MATCH ? AND k = ? ORDER BY v.distance",
            (sqlite_vec.serialize_float32(vector), limit),
        ).fetchall()
        return [(Chunk(source, page, text), round(1.0 - distance, 4)) for source, page, text, distance in rows]

    def close(self) -> None:
        self.db.close()
