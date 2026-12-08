from __future__ import annotations


def format_sources(results: list[dict]) -> list[dict]:
    sources = []
    seen = set()
    for item in results:
        chunk = item["chunk"]
        key = (chunk.source, chunk.page)
        if key in seen:
            continue
        seen.add(key)
        sources.append({"source": chunk.source, "page": chunk.page, "chunk_id": chunk.chunk_id, "text": chunk.text})
    return sources


def build_context(results: list[dict]) -> str:
    blocks = []
    for i, item in enumerate(results, start=1):
        chunk = item["chunk"]
        blocks.append(f"[Source {i}: {chunk.source}, page {chunk.page}]\n{chunk.text}")
    return "\n\n".join(blocks)
