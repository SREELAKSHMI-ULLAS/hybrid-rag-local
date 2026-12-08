from __future__ import annotations
import faiss
import numpy as np
from .chunking import Chunk
from .embeddings import EmbeddingEngine


class VectorIndex:
    def __init__(self, chunks: list[Chunk], embedder: EmbeddingEngine):
        self.chunks = chunks
        self.embedder = embedder
        vectors = embedder.encode([chunk.text for chunk in chunks])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query: str, top_k: int = 8) -> list[dict]:
        query_vector = self.embedder.encode([query])
        scores, indices = self.index.search(query_vector, min(top_k, len(self.chunks)))
        results = []
        for rank, (score, index) in enumerate(zip(scores[0], indices[0]), start=1):
            if index < 0:
                continue
            results.append({"chunk": self.chunks[int(index)], "score": float(score), "rank": rank})
        return results
