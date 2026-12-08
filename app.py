from __future__ import annotations

import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv

from backend.ingestion import extract_pdf_pages
from backend.chunking import make_chunks
from backend.embeddings import EmbeddingEngine, DEFAULT_EMBEDDING_MODEL
from backend.hybrid_retrieval import HybridRetriever
from backend.reranker import Reranker, DEFAULT_RERANKER_MODEL
from backend.generator import generate_answer, ollama_status, DEFAULT_LOCAL_MODEL
from backend.citations import format_sources
from evaluation.comparison import compare_retrieval

load_dotenv()

st.set_page_config(page_title="Hybrid RAG Document Assistant", page_icon="📚", layout="wide")
st.title("📚 Production Hybrid RAG Document Assistant")
st.caption("Ask questions over your PDFs using BM25 + dense vector retrieval + cross-encoder reranking, with page-level source citations.")

if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "documents" not in st.session_state:
    st.session_state.documents = []
if "embedder" not in st.session_state:
    st.session_state.embedder = None
if "reranker" not in st.session_state:
    st.session_state.reranker = None

with st.sidebar:
    st.header("⚙️ Settings")
    st.markdown("**Local LLM (Ollama)**")
    model_name = st.text_input("Installed Ollama model", value=os.getenv("OLLAMA_MODEL", DEFAULT_LOCAL_MODEL),
                               help="Must match a model shown by `ollama list`.")
    ollama_ok, ollama_message = ollama_status()
    if ollama_ok:
        st.success(ollama_message)
    else:
        st.warning("Ollama is not reachable. Start it in the Codespaces terminal before generating answers.")
    st.caption("No Gemini, Groq, or other hosted LLM API key is used.")
    st.divider()
    chunk_size = st.slider("Chunk size (words)", 100, 500, 220, 20)
    overlap = st.slider("Chunk overlap (words)", 0, 100, 40, 10)
    top_k = st.slider("Final passages", 2, 10, 5)
    candidate_k = st.slider("Candidates per retriever", 5, 40, 20, 5)
    use_reranker = st.checkbox("Use cross-encoder reranker", value=True)
    st.caption("First run downloads embedding and reranker models. A CPU-only Codespace may take a few minutes.")
    if st.button("Clear indexed documents", use_container_width=True):
        st.session_state.retriever = None
        st.session_state.chunks = []
        st.session_state.documents = []
        st.session_state.embedder = None
        st.session_state.reranker = None
        st.rerun()

st.subheader("1. Upload documents")
uploads = st.file_uploader("Choose one or more technical PDFs or research papers", type=["pdf"], accept_multiple_files=True)
col_a, col_b = st.columns([1, 3])
with col_a:
    process_clicked = st.button("Process PDFs", type="primary", disabled=not uploads, use_container_width=True)
with col_b:
    st.caption("Text-based PDFs work best. Scanned PDFs require OCR, which is not included in this starter version.")

if process_clicked and uploads:
    try:
        with st.spinner("Extracting PDF text and creating chunks..."):
            file_payloads = [(f.name, f.getvalue()) for f in uploads]
            pages = extract_pdf_pages(file_payloads)
            chunks = make_chunks(pages, chunk_size=chunk_size, overlap=overlap)
            if not chunks:
                st.error("No selectable text was found. This may be a scanned PDF. Try a text-based PDF.")
            else:
                st.session_state.documents = [f.name for f in uploads]
                st.session_state.chunks = chunks
        if chunks:
            with st.spinner("Loading embedding model and building BM25 + FAISS indexes..."):
                embedder = EmbeddingEngine(DEFAULT_EMBEDDING_MODEL)
                retriever = HybridRetriever(chunks, embedder)
                st.session_state.embedder = embedder
                st.session_state.retriever = retriever
            st.success(f"Indexed {len(uploads)} PDF(s), {len(pages)} text page(s), and {len(chunks)} chunk(s).")
    except Exception as exc:
        st.exception(exc)

if st.session_state.retriever:
    st.success("Indexed documents: " + ", ".join(st.session_state.documents))
    st.subheader("2. Ask a question")
    query = st.text_area("Your question", placeholder="Example: What are the major limitations of the proposed methodology?", height=90)
    if st.button("Retrieve and generate answer", type="primary", disabled=not query.strip()):
        try:
            with st.spinner("Running BM25, dense vector search, and hybrid fusion..."):
                retrieval = st.session_state.retriever.retrieve(query.strip(), top_k=top_k, candidate_k=candidate_k)
            candidates = retrieval["hybrid"]
            if use_reranker:
                with st.spinner("Reranking candidate passages..."):
                    if st.session_state.reranker is None:
                        st.session_state.reranker = Reranker(DEFAULT_RERANKER_MODEL)
                    final_results = st.session_state.reranker.rerank(query.strip(), candidates, top_k=top_k)
            else:
                final_results = candidates[:top_k]
            st.session_state.last_retrieval = retrieval
            st.session_state.last_results = final_results
            st.session_state.last_query = query.strip()
            with st.spinner(f"Generating a grounded answer locally with {model_name}..."):
                try:
                    answer = generate_answer(query.strip(), final_results, model=model_name)
                    st.session_state.last_answer = answer
                except Exception as exc:
                    st.session_state.last_answer = None
                    st.error(str(exc))
        except Exception as exc:
            st.exception(exc)

    if st.session_state.get("last_query"):
        st.subheader("3. Answer")
        if st.session_state.get("last_answer"):
            st.markdown(st.session_state.last_answer)
        else:
            st.info("Retrieval completed, but local answer generation did not finish. Check that Ollama is running and the selected model is installed.")
        st.subheader("4. Retrieved evidence and citations")
        for i, source in enumerate(format_sources(st.session_state.get("last_results", [])), start=1):
            with st.expander(f"[{i}] {source['source']} — Page {source['page']}"):
                st.write(source["text"])
                st.caption(f"Chunk ID: {source['chunk_id']}")

        st.subheader("5. Retrieval comparison")
        comparison = compare_retrieval(st.session_state.last_retrieval)
        tabs = st.tabs(list(comparison.keys()))
        for tab, (method, results) in zip(tabs, comparison.items()):
            with tab:
                if not results:
                    st.info("No results.")
                for rank, item in enumerate(results, start=1):
                    chunk = item["chunk"]
                    score = item.get("score", item.get("rerank_score", 0.0))
                    st.markdown(f"**Rank {rank} · {chunk.source} · Page {chunk.page} · Score {score:.4f}**")
                    st.write(chunk.text)
                    st.divider()
else:
    st.info("Upload PDF files and click **Process PDFs** to build your document search index.")

with st.expander("About this implementation"):
    st.markdown("""
    - **BM25:** lexical keyword retrieval using `rank-bm25`.
    - **Dense retrieval:** normalized Sentence Transformer embeddings searched with FAISS inner product (cosine similarity).
    - **Hybrid retrieval:** Reciprocal Rank Fusion (RRF), which combines rankings without directly mixing incomparable raw scores.
    - **Reranking:** cross-encoder scores query-passage pairs and reorders hybrid candidates.
    - **Generation:** a local Ollama model receives only retrieved passages and is instructed to cite source labels and avoid unsupported claims. No LLM API key is required.
    - **Citations:** each chunk retains its original PDF filename and 1-based page number.

    This is a complete working baseline, not a claim of production security or enterprise-scale deployment. Uploaded files and indexes remain in the running app's memory; restarting the Codespace clears the index.
    """)
