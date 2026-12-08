from __future__ import annotations

from dataclasses import dataclass
from .ingestion import PageText


@dataclass
class Chunk:
    chunk_id: str
    source: str
    page: int
    text: str


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be smaller than chunk_size")
    result = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        result.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return result


def make_chunks(pages: list[PageText], chunk_size: int = 220, overlap: int = 40) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        for part_no, text in enumerate(_split_text(page.text, chunk_size, overlap), start=1):
            chunks.append(Chunk(
                chunk_id=f"{page.source}::p{page.page}::c{part_no}",
                source=page.source,
                page=page.page,
                text=text,
            ))
    return chunks
