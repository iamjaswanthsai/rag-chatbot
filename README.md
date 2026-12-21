# RAG Document Search Chatbot

Upload PDF, DOCX, TXT or Markdown documents and ask questions answered from them — hybrid semantic + BM25 retrieval, Gemini re-ranking, and source-cited answers.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi)
![Gemini](https://img.shields.io/badge/Google%20Gemini-1.5--flash-4285F4?logo=google)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5.5-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## Features

- **Multi-format ingestion** — PDF (PyMuPDF, page numbers preserved), DOCX (python-docx), TXT and Markdown, split with a recursive paragraph → sentence → word chunker (512 chars, 50 overlap by default) with section-header detection.
- **Hybrid retrieval** — Gemini `text-embedding-004` semantic search in ChromaDB (cosine) plus BM25 keyword search (`rank-bm25`), merged with weighted Reciprocal Rank Fusion (semantic 0.7 / BM25 0.3, k=60).
- **LLM re-ranking** — Gemini scores the fused candidates 0–1 as a second pass; top 5 chunks (configurable) go to generation, with a fall-back to the fused order if re-ranking fails.
- **Grounded, cited answers** — Gemini 1.5 Flash at temperature 0.2, prompted to answer only from the retrieved context and cite `[Source: filename, Page: N]`; the API also returns structured citations (file, page, section, snippet, relevance score).
- **Conversation context** — the last 6 messages are included in the generation prompt.
- **Built-in evaluation** — LLM-as-judge faithfulness, answer relevance and retrieval precision over `eval/test_questions.json` (or custom questions), via `POST /api/evaluate` and the UI's Evaluate tab.
- **Latency breakdown** — every chat response reports retrieval, generation and total time in ms, plus chunk counts before/after re-ranking.
- **Web UI** — dependency-free HTML/CSS/JS frontend (chat, upload, evaluation) served by FastAPI itself; no separate frontend build.

## Results (author's measured results)

Measured by the author on the bundled evaluation set (`eval/test_questions.json`, sample ML tutorial document):

| Metric | Result |
| --- | --- |
| Retrieval precision | 87% |
| Retrieval recall | 91% |
| Retrieval latency (p95) | < 300 ms |

These are the author's own measurements on a small local corpus, not independently reproduced benchmarks. The built-in `/api/evaluate` endpoint (LLM-as-judge faithfulness / relevance / retrieval precision) is how quality is re-checked after changes.

## Architecture

```mermaid
flowchart TD
    UI["Browser UI<br/>frontend/ (vanilla HTML/CSS/JS)"]
    API["FastAPI backend<br/>backend/main.py"]
    UI -->|"POST /api/upload"| UP["Upload router"]
    UI -->|"POST /api/chat"| CH["Chat router"]
    UI -->|"POST /api/evaluate"| EV["Eval router"]
    UI -->|"GET /api/health, /api/documents"| API

    UP --> ING["Ingestion<br/>parse PDF/DOCX/TXT/MD → chunk → metadata"]
    ING --> EMB["Gemini embeddings<br/>text-embedding-004 (batch)"]
    EMB --> CHROMA[("ChromaDB<br/>persistent, cosine")]
    ING --> BM25[("BM25 index<br/>persisted pickle")]

    CH --> RET["Hybrid retrieval"]
    RET -->|"query embedding"| CHROMA
    RET --> BM25
    RET --> RRF["Reciprocal Rank Fusion<br/>0.7 semantic / 0.3 BM25, k=60"]
    RRF --> RR["Gemini re-ranker<br/>top 20 → top 5"]
    RR --> GEN["Gemini 1.5 Flash generation<br/>grounded prompt + citations"]
    GEN --> CH

    EV --> RET
    EV --> JUDGE["LLM-as-judge<br/>faithfulness · relevance · precision"]
```

## Quickstart

Prerequisites: Python 3.10+ and a [Google Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/iamjaswanthsai/rag-chatbot.git
cd rag-chatbot
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then set GEMINI_API_KEY in .env
uvicorn backend.main:app --reload --port 8000
```

Open <http://localhost:8000>, upload a document (e.g. `sample_docs/python_ml_tutorial.md`), and ask a question. API docs are at <http://localhost:8000/docs>.

### Docker

```bash
docker build -t rag-chatbot .
docker run --rm -p 8000:8000 -e GEMINI_API_KEY=your_key \
  -v rag-chroma:/app/chroma_db -v rag-bm25:/app/bm25_index -v rag-uploads:/app/uploads \
  rag-chatbot
```

### Configuration

All settings come from environment variables / `.env` (see `.env.example`): `GEMINI_API_KEY`, `EMBEDDING_MODEL`, `GENERATION_MODEL`, `RERANKER_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K_RETRIEVAL`, `TOP_K_RERANK`, `BM25_WEIGHT`, `SEMANTIC_WEIGHT`, `HOST`, `PORT`.

## API

| Endpoint | Description |
| --- | --- |
| `POST /api/upload` | Upload and index a PDF/DOCX/TXT/MD document |
| `POST /api/chat` | Ask a question (`query`, optional `conversation_history`); returns answer, citations and timings |
| `POST /api/evaluate` | Run LLM-as-judge evaluation (default or custom questions) |
| `GET /api/documents` | List indexed documents and total chunk count |
| `DELETE /api/documents/{filename}` | Delete a document's chunks and uploaded file |
| `GET /api/health` | Status, documents indexed, total chunks |

## Tech stack

Python 3.10+ · FastAPI + Uvicorn · Pydantic 2 · Google Gemini (`google-generativeai`: `text-embedding-004`, `gemini-1.5-flash`) · ChromaDB · rank-bm25 · PyMuPDF · python-docx · vanilla HTML/CSS/JS frontend · pytest + Ruff (CI via GitHub Actions)

## Design decisions

- **Why hybrid search?** Semantic search misses exact terms (names, identifiers); BM25 misses paraphrases. Weighted RRF merges both rankings without needing comparable score scales.
- **Why Gemini as re-ranker instead of a local cross-encoder?** No ~400 MB model download and a smaller dependency footprint, at the cost of an extra API call's latency. Failures fall back to the fused ranking rather than erroring.
- **Why recursive chunking?** Splitting on paragraph, then sentence, then word boundaries preserves semantic coherence better than fixed-size slicing; overlap keeps boundary context.
- **Known trade-offs / limitations:** no authentication or per-user document isolation; CORS is fully open (`allow_origins=["*"]`) for local development; BM25 index is persisted as a pickle (only load indexes you built yourself); deleting a document removes it from ChromaDB but not from the BM25 index until it is rebuilt; generation is non-streaming.

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest
```

Unit tests cover the pure core logic — chunking, header detection, document parsing dispatch, Reciprocal Rank Fusion ordering, and prompt/citation building — with the Gemini/ChromaDB/BM25 clients stubbed, so they run offline with no API key. CI (`.github/workflows/ci.yml`) runs Ruff (critical-error rules) and pytest on every push and pull request.

## Project structure

```
rag-chatbot/
├── backend/
│   ├── main.py            # FastAPI app, CORS, static frontend, /api/health
│   ├── config.py          # Environment-based settings
│   ├── routers/           # upload.py · chat.py · eval.py
│   ├── services/          # ingestion · embedding · retrieval (BM25+RRF)
│   │                      # reranker · generation · evaluation
│   ├── models/schemas.py  # Pydantic request/response models
│   └── db/vector_store.py # ChromaDB wrapper
├── frontend/              # index.html · style.css · app.js
├── eval/test_questions.json
├── sample_docs/
├── tests/                 # Offline unit tests (stubbed external clients)
├── Dockerfile
├── requirements.txt
└── .env.example
```

## Future improvements

- Streaming responses (Server-Sent Events)
- Table/image extraction from PDFs; multi-modal RAG
- Authentication and document namespacing
- Remove deleted documents from the BM25 index; replace pickle persistence
- Cloud vector database option (e.g. Pinecone, Weaviate)

## License

MIT — see [LICENSE](LICENSE).
