from __future__ import annotations
from .chunking import Chunk
from .keyword_search import KeywordIndex
from .vector_search import VectorIndex


def reciprocal_rank_fusion(keyword_results: list[dict], vector_results: list[dict], rrf_k: int = 60) -> list[dict]:
    """Merge two ranked lists without assuming their raw scores are comparable."""
    merged: dict[str, dict] = {}
    for method, results in (("BM25", keyword_results), ("Dense", vector_results)):
        for item in results:
            chunk: Chunk = item["chunk"]
            key = chunk.chunk_id
            if key not in merged:
                merged[key] = {"chunk": chunk, "score": 0.0, "methods": [], "bm25_score": None, "dense_score": None}
            merged[key]["score"] += 1.0 / (rrf_k + item["rank"])
            merged[key]["methods"].append(method)
            merged[key]["bm25_score" if method == "BM25" else "dense_score"] = item["score"]
    return sorted(merged.values(), key=lambda item: item["score"], reverse=True)


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedder):
        self.chunks = chunks
        self.keyword_index = KeywordIndex(chunks)
        self.vector_index = VectorIndex(chunks, embedder)

    def retrieve(self, query: str, top_k: int = 8, candidate_k: int = 20) -> dict:
        keyword = self.keyword_index.search(query, candidate_k)
        dense = self.vector_index.search(query, candidate_k)
        hybrid = reciprocal_rank_fusion(keyword, dense)[:top_k]
        return {"bm25": keyword[:top_k], "dense": dense[:top_k], "hybrid": hybrid}
