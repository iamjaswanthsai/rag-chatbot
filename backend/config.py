"""
Configuration module for the RAG Chatbot.
Loads settings from environment variables with sensible defaults.
"""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file from project root
PROJECT_ROOT = Path(__file__).parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class Settings:
    """Application settings loaded from environment variables."""

    # --- API Keys ---
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

    # --- Model Configuration ---
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "models/text-embedding-004")
    GENERATION_MODEL: str = os.getenv("GENERATION_MODEL", "gemini-1.5-flash")
    RERANKER_MODEL: str = os.getenv("RERANKER_MODEL", "gemini-1.5-flash")

    # --- Chunking Configuration ---
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    # --- Retrieval Configuration ---
    TOP_K_RETRIEVAL: int = int(os.getenv("TOP_K_RETRIEVAL", "20"))
    TOP_K_RERANK: int = int(os.getenv("TOP_K_RERANK", "5"))
    BM25_WEIGHT: float = float(os.getenv("BM25_WEIGHT", "0.3"))
    SEMANTIC_WEIGHT: float = float(os.getenv("SEMANTIC_WEIGHT", "0.7"))

    # --- Server Configuration ---
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))

    # --- Paths ---
    UPLOAD_DIR: Path = PROJECT_ROOT / "uploads"
    CHROMA_DB_DIR: Path = PROJECT_ROOT / "chroma_db"
    BM25_INDEX_DIR: Path = PROJECT_ROOT / "bm25_index"

    def __init__(self):
        """Ensure required directories exist."""
        self.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        self.CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)
        self.BM25_INDEX_DIR.mkdir(parents=True, exist_ok=True)

        if not self.GEMINI_API_KEY:
            print(
                "⚠️  WARNING: GEMINI_API_KEY is not set. "
                "Set it in your .env file or as an environment variable."
            )


settings = Settings()
