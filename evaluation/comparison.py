from __future__ import annotations


def compare_retrieval(retrieval_output: dict) -> dict:
    """Return a comparable view of BM25, Dense, and Hybrid results for the UI."""
    return {
        "BM25": retrieval_output.get("bm25", []),
        "Dense Vector": retrieval_output.get("dense", []),
        "Hybrid (RRF)": retrieval_output.get("hybrid", []),
    }
