# 🔍 RAG Document Search Chatbot

A production-grade **Retrieval-Augmented Generation (RAG)** system that lets you upload documents and ask intelligent questions with source-cited answers.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi)
![Gemini](https://img.shields.io/badge/Google%20Gemini-1.5-4285F4?logo=google)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20DB-orange)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 📄 **Multi-Format Ingestion** | Upload PDF, DOCX, TXT, and Markdown files |
| 🔀 **Hybrid Search** | Combines semantic embeddings (Gemini) + BM25 keyword search |
| 🏆 **Reciprocal Rank Fusion** | Merges results from both retrieval methods for better recall |
| 🎯 **Cross-Encoder Re-ranking** | Gemini-powered second-pass relevance scoring |
| 📝 **Source Citations** | Every answer includes cited sources with page numbers and relevance scores |
| 💬 **Conversation Memory** | Maintains context within a chat session |
| 📊 **Evaluation Dashboard** | LLM-as-judge metrics: Faithfulness, Relevance, Retrieval Precision |
| 🎨 **Premium Dark UI** | Glassmorphism design with animations and responsive layout |

---

## 🏗️ Architecture

```
                    ┌──────────────────────────────────┐
                    │         User Interface           │
                    │  (Chat + Upload + Eval Dashboard) │
                    └──────────────┬───────────────────┘
                                   │
                    ┌──────────────▼───────────────────┐
                    │        FastAPI Backend            │
                    │  /api/upload  /api/chat  /api/eval│
                    └──────────────┬───────────────────┘
                                   │
              ┌────────────────────┼────────────────────┐
              ▼                    ▼                     ▼
     ┌────────────────┐  ┌────────────────┐   ┌────────────────┐
     │   Ingestion    │  │   Retrieval    │   │  Generation    │
     │   Pipeline     │  │   Pipeline     │   │  Pipeline      │
     │                │  │                │   │                │
     │ Parse → Chunk  │  │ Semantic Search│   │ Context Build  │
     │ → Embed → Store│  │ + BM25 Search  │   │ → Gemini LLM   │
     │                │  │ → RRF Fusion   │   │ → Citations    │
     └───────┬────────┘  │ → Re-rank      │   └────────────────┘
             │           └───────┬────────┘
             ▼                   ▼
     ┌─────────────────────────────────┐
     │          ChromaDB               │
     │     (Vector Database)           │
     │  + BM25 Index (Persisted)       │
     └─────────────────────────────────┘
```

### Retrieval Pipeline Detail

```
User Query
    ├──→ Gemini Embedding → ChromaDB Cosine Search (top 20) ──┐
    │                                                          ├──→ Reciprocal Rank Fusion → top 10
    └──→ BM25 Tokenized Keyword Search (top 20) ──────────────┘
                                                                        │
                                                               Gemini Cross-Encoder Re-rank
                                                                        │
                                                                    top 5 chunks → LLM Generation
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Google Gemini API key ([Get one free](https://aistudio.google.com/apikey))

### Setup

```bash
# 1. Navigate to the project
cd rag-chatbot

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY

# 5. Run the server
uvicorn backend.main:app --reload --port 8000
```

### Usage

1. Open `http://localhost:8000` in your browser
2. Upload documents using the sidebar drag-and-drop zone
3. Ask questions in the chat interface
4. View source citations and performance metrics with each answer
5. Switch to the "Evaluate" tab to run RAG benchmarks

---

## 📊 Evaluation Metrics

The built-in evaluation system uses **LLM-as-Judge** to score three key dimensions:

| Metric | What It Measures | Method |
|--------|-----------------|--------|
| **Faithfulness** | Is the answer grounded in retrieved context? | Gemini judges if claims are supported |
| **Answer Relevance** | Does the answer address the user's question? | Gemini scores question-answer alignment |
| **Retrieval Precision@5** | Are the retrieved chunks actually relevant? | Gemini evaluates each retrieved passage |

---

## 🔧 Technical Design Decisions

### Why Hybrid Search (Semantic + BM25)?
Pure semantic search can miss exact keyword matches (e.g., specific technical terms or names). BM25 excels at exact matching. Combining both via **Reciprocal Rank Fusion** gives the best of both worlds.

### Why Gemini as Re-ranker Instead of sentence-transformers?
- No need to download large models (~400MB+ for cross-encoders)
- Gemini understands nuanced query-passage relationships
- Keeps the dependency footprint small
- Trade-off: slightly higher latency (but more accurate)

### Why Recursive Character Splitting?
Fixed-size chunking can break sentences and lose context. Our recursive strategy:
1. First tries to split on paragraph boundaries
2. Falls back to sentence boundaries
3. Last resort: word boundaries
This preserves semantic coherence within each chunk.

---

## 📁 Project Structure

```
rag-chatbot/
├── backend/
│   ├── main.py              # FastAPI app entry point
│   ├── config.py             # Environment-based settings
│   ├── routers/
│   │   ├── upload.py          # Document upload + indexing
│   │   ├── chat.py            # RAG query pipeline
│   │   └── eval.py            # Evaluation benchmarks
│   ├── services/
│   │   ├── ingestion.py       # Document parsing + chunking
│   │   ├── embedding.py       # Gemini embedding generation
│   │   ├── retrieval.py       # Hybrid search + RRF
│   │   ├── reranker.py        # Cross-encoder re-ranking
│   │   ├── generation.py      # LLM response + citations
│   │   └── evaluation.py      # RAG eval metrics
│   ├── models/
│   │   └── schemas.py         # Pydantic data models
│   └── db/
│       └── vector_store.py    # ChromaDB wrapper
├── frontend/
│   ├── index.html             # Chat UI
│   ├── style.css              # Premium dark theme
│   └── app.js                 # Frontend logic
├── eval/
│   └── test_questions.json    # Evaluation dataset
├── sample_docs/               # Demo documents
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🔮 Future Improvements

- [ ] Streaming responses via Server-Sent Events
- [ ] Table and image extraction from PDFs
- [ ] Multi-modal RAG (images + text)
- [ ] User authentication and document namespacing
- [ ] Deployment with Docker + docker-compose
- [ ] Integration with cloud vector databases (Pinecone, Weaviate)

---

## 📄 License

MIT License — feel free to use this in your portfolio and projects.
