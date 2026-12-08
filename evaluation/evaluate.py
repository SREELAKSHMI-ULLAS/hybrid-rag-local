from __future__ import annotations
from typing import Callable


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    for rank, item_id in enumerate(retrieved_ids, start=1):
        if item_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    return len(set(retrieved_ids[:k]) & relevant_ids) / len(relevant_ids)


def evaluate_queries(queries: list[dict], search_fn: Callable, k: int = 5) -> dict:
    if not queries:
        return {"queries": 0, "recall_at_k": 0.0, "mrr": 0.0}
    recalls, mrrs = [], []
    for item in queries:
        results = search_fn(item["query"])
        ids = [r["chunk"].chunk_id for r in results]
        relevant = set(item.get("relevant_chunk_ids", []))
        recalls.append(recall_at_k(ids, relevant, k))
        mrrs.append(reciprocal_rank(ids, relevant))
    return {"queries": len(queries), f"recall_at_{k}": sum(recalls) / len(recalls), "mrr": sum(mrrs) / len(mrrs)}
