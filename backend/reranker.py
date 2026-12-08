from __future__ import annotations
from sentence_transformers import CrossEncoder

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
        if not candidates:
            return []
        pairs = [(query, item["chunk"].text) for item in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)
        reranked = []
        for item, score in zip(candidates, scores):
            copied = dict(item)
            copied["rerank_score"] = float(score)
            reranked.append(copied)
        return sorted(reranked, key=lambda item: item["rerank_score"], reverse=True)[:top_k]
