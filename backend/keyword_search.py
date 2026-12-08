from __future__ import annotations
import re
from rank_bm25 import BM25Okapi
from .chunking import Chunk


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


class KeywordIndex:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.corpus = [tokenize(chunk.text) for chunk in chunks]
        self.index = BM25Okapi(self.corpus) if self.corpus else None

    def search(self, query: str, top_k: int = 8) -> list[dict]:
        if not self.index:
            return []
        scores = self.index.get_scores(tokenize(query))
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
        return [
            {"chunk": self.chunks[i], "score": float(score), "rank": rank}
            for rank, (i, score) in enumerate(ranked[:top_k], start=1)
        ]
