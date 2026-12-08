# Local Hybrid RAG Document Assistant (No LLM API Key)

A Streamlit application for asking questions over technical PDFs using:
- BM25 keyword retrieval
- Sentence Transformer dense embeddings + FAISS
- Reciprocal Rank Fusion (hybrid retrieval)
- Cross-encoder reranking
- **Local LLM answer generation through Ollama**
- PDF filename and page-level citations

No Gemini, Groq, OpenAI, or other hosted LLM API key is needed. The embedding model,
reranker, and answer-generation model run locally in the Codespace. Model files must
be downloaded once; after that, inference is local.

## 1. Create the Codespace environment

Open a GitHub Codespace for this repository, then run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Install Ollama

Run in the Codespaces terminal:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Start the Ollama server in the background:

```bash
ollama serve > /tmp/ollama.log 2>&1 &
```

Wait a few seconds, then download a compact local model:

```bash
ollama pull qwen2.5:1.5b
```

Check that it is installed:

```bash
ollama list
```

The model download is several hundred MB and may take a while. The first use of the
embedding and reranker models also downloads their model files. A Codespace with
limited RAM/CPU may run slowly. If the model is too slow, try another small Ollama
model and enter its exact name in the app sidebar.

## 3. Start the application

Keep Ollama running, activate the virtual environment if needed, then run:

```bash
source .venv/bin/activate
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Open forwarded port **8501** in the Codespaces Ports panel.

## 4. Use the application

1. Upload one or more text-based PDF research papers.
2. Click **Process PDFs**. This extracts text, tracks page numbers, creates chunks,
   builds the BM25 index, and builds the FAISS vector index.
3. Enter a question and click **Retrieve and generate answer**.
4. The app searches BM25 and dense vectors, fuses the rankings with RRF, optionally
   reranks candidates, and asks the local Ollama model to answer from the passages.
5. Expand evidence cards to inspect the retrieved text and its original PDF page.
6. Compare BM25, Dense Vector, and Hybrid results in the retrieval comparison tabs.

## Architecture

```text
PDFs
  |
  v
PDF text extraction (PyMuPDF) -> page-aware chunks
  |                                  |
  v                                  v
BM25 keyword index              Sentence Transformer embeddings
  |                                  |
  |                             FAISS vector index
  |                                  |
  +------------+---------------------+
               |
       Reciprocal Rank Fusion
               |
       Cross-encoder reranker
               |
       Retrieved evidence + page metadata
               |
       Local Ollama LLM (no API key)
               |
       Answer with [Source N] citations
```

## Important notes

- This starter supports text-based PDFs. Scanned/image-only PDFs need OCR, which is
  not included.
- “No API key” does not mean “no downloads”: Ollama, embedding, and reranker model
  files must be downloaded into the Codespace before they can run.
- Once downloaded, the LLM inference request is sent to the Ollama server on
  `127.0.0.1` inside the same Codespace; no hosted generation API is called.
- Internet is needed for initial package/model downloads. Runtime document retrieval
  and answer generation are local.
- The app currently keeps the processed index in Streamlit session memory. Restarting
  the app clears it; upload and process the PDFs again.
- This version does not include OCR, authentication, multi-user storage, or persistent
  vector indexing.
- Model output quality depends on the local model. Small models may miss nuance;
  always verify the answer against the displayed source passages.

## Troubleshooting

### `ollama: command not found`
Re-run the Ollama installation command and open a fresh terminal if necessary.

### Ollama is not reachable
Start it with:

```bash
ollama serve > /tmp/ollama.log 2>&1 &
```

Inspect its log:

```bash
tail -50 /tmp/ollama.log
```

### Model not found
Check `ollama list`, then pull the model:

```bash
ollama pull qwen2.5:1.5b
```

Make sure the model name in the app sidebar exactly matches `ollama list`.

### Python dependency installation fails
Use a Codespace with adequate disk and memory. PyTorch/Sentence Transformers are
large packages. Install dependencies in a fresh `.venv` and avoid mixing multiple
PyTorch builds in the same environment.

### PDF has no extracted text
The PDF may be scanned. This version needs a text-based PDF; OCR is not bundled.
