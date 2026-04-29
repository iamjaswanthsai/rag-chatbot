"""
RAG Chatbot — FastAPI Application Entry Point.

A production-grade Retrieval-Augmented Generation system featuring:
- Multi-format document ingestion (PDF, DOCX, TXT, Markdown)
- Hybrid search (Semantic + BM25) with Reciprocal Rank Fusion
- Gemini-powered re-ranking and response generation
- Source citations with relevance scores
- RAG evaluation metrics (faithfulness, relevance, precision)
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from backend.routers import upload, chat, eval
from backend.db.vector_store import vector_store
from backend.models.schemas import HealthResponse

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(name)-30s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application Setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="RAG Document Search Chatbot",
    description=(
        "A production-grade RAG system with hybrid retrieval, "
        "re-ranking, and evaluation metrics."
    ),
    version="1.0.0",
)

# CORS — allow frontend to communicate with backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Include Routers
# ---------------------------------------------------------------------------
app.include_router(upload.router)
app.include_router(chat.router)
app.include_router(eval.router)

# ---------------------------------------------------------------------------
# Static Files — Serve Frontend
# ---------------------------------------------------------------------------
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def serve_frontend():
    """Serve the main frontend page."""
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "RAG Chatbot API is running. Visit /docs for API documentation."}


# ---------------------------------------------------------------------------
# Health Check
# ---------------------------------------------------------------------------
@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """Return the health status of the application."""
    return HealthResponse(
        status="healthy",
        documents_indexed=len(vector_store.get_unique_sources()),
        total_chunks=vector_store.count,
    )


# ---------------------------------------------------------------------------
# Startup Event
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def startup():
    """Log startup information."""
    logger.info("=" * 60)
    logger.info("  RAG Document Search Chatbot — Starting Up")
    logger.info(f"  Documents indexed: {len(vector_store.get_unique_sources())}")
    logger.info(f"  Total chunks: {vector_store.count}")
    logger.info(f"  API docs: http://localhost:8000/docs")
    logger.info("=" * 60)


# ---------------------------------------------------------------------------
# Run with: uvicorn backend.main:app --reload
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    from backend.config import settings

    uvicorn.run(
        "backend.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=True,
    )
