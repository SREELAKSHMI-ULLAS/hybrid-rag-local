from __future__ import annotations

import requests
from .citations import build_context

DEFAULT_LOCAL_MODEL = "qwen2.5:1.5b"
OLLAMA_URL = "http://127.0.0.1:11434"


SYSTEM_INSTRUCTION = """You are a careful document question-answering assistant.
Answer ONLY using the supplied document context. Do not use outside knowledge.
If the context does not contain enough information, say so clearly.
Cite factual claims with the exact source labels supplied, such as [Source 1].
Never invent citations, page numbers, quotations, or facts.
Separate direct evidence from interpretation and keep the answer focused."""


def ollama_status() -> tuple[bool, str]:
    """Return whether the local Ollama server can be reached."""
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        response.raise_for_status()
        return True, "Ollama is running."
    except requests.RequestException as exc:
        return False, f"Cannot reach local Ollama at {OLLAMA_URL}: {exc}"


def generate_answer(
    query: str,
    results: list[dict],
    model: str = DEFAULT_LOCAL_MODEL,
    temperature: float = 0.1,
) -> str:
    if not results:
        return ("I could not find relevant passages in the uploaded documents, "
                "so I cannot answer this question from the available sources.")

    context = build_context(results)
    prompt = (
        f"{SYSTEM_INSTRUCTION}\n\n"
        f"DOCUMENT CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{query}\n\n"
        "Write a clear answer with inline source labels. Finish with a short "
        "Sources list. Each source must match the supplied source label and page."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": float(temperature)},
    }
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat", json=payload, timeout=(10, 600)
        )
        response.raise_for_status()
        data = response.json()
        answer = data.get("message", {}).get("content", "").strip()
        if not answer:
            raise RuntimeError("Ollama returned an empty answer.")
        return answer
    except requests.Timeout as exc:
        raise RuntimeError(
            "The local model took too long to respond. Try a smaller model "
            "or reduce the number of retrieved passages."
        ) from exc
    except requests.RequestException as exc:
        detail = getattr(exc.response, "text", "") if getattr(exc, "response", None) is not None else str(exc)
        raise RuntimeError(
            f"Could not generate an answer with Ollama. Is Ollama running and "
            f"is model '{model}' downloaded? Details: {detail}"
        ) from exc
