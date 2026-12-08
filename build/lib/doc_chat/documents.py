"""Reading documents and splitting them into chunks that keep their source and page."""
from __future__ import annotations

import re
from dataclasses import dataclass
from io import BytesIO

from pypdf import PdfReader

SUPPORTED = (".pdf", ".txt", ".md")
CHUNK_CHARS = 900
OVERLAP_CHARS = 150


class UnsupportedDocument(ValueError):
    pass


@dataclass(frozen=True)
class Chunk:
    source: str
    page: int  # 1-based; text files count as one page
    text: str


def pages(content: bytes, filename: str) -> list[str]:
    name = filename.lower()
    if name.endswith(".pdf") or content[:5] == b"%PDF-":
        try:
            reader = PdfReader(BytesIO(content))
            return [page.extract_text() or "" for page in reader.pages]
        except Exception as error:
            raise UnsupportedDocument(f"{filename}: PDF-ul nu poate fi citit.") from error
    if name.endswith((".txt", ".md")):
        try:
            return [content.decode("utf-8-sig")]
        except UnicodeDecodeError as error:
            raise UnsupportedDocument(f"{filename}: textul nu este UTF-8.") from error
    raise UnsupportedDocument(f"{filename}: sunt acceptate doar {', '.join(SUPPORTED)}.")


def chunks(content: bytes, filename: str) -> list[Chunk]:
    result = []
    for number, text in enumerate(pages(content, filename), start=1):
        for piece in split(text):
            result.append(Chunk(filename, number, piece))
    if not result:
        raise UnsupportedDocument(f"{filename}: documentul nu conține text.")
    return result


def split(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    """Paragraph-aware chunks: paragraphs are joined up to `size`, long paragraphs are cut at sentence ends."""
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    pieces: list[str] = []
    for paragraph in filter(None, paragraphs):
        if len(paragraph) <= size:
            pieces.append(paragraph)
            continue
        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        current = ""
        for sentence in sentences:
            if current and len(current) + len(sentence) + 1 > size:
                pieces.append(current)
                current = current[-overlap:].split(" ", 1)[-1] + " " + sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            pieces.append(current)
    merged: list[str] = []
    for piece in pieces:
        if merged and len(merged[-1]) + len(piece) + 1 <= size // 2:
            merged[-1] = f"{merged[-1]}\n{piece}"
        else:
            merged.append(piece)
    return merged
