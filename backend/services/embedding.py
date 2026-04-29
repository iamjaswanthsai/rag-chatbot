"""
Embedding Service.

Generates text embeddings using Google Gemini's text-embedding-004 model.
Supports both single-text and batch embedding generation.
"""

from __future__ import annotations

import logging
from typing import Union

import google.generativeai as genai

from backend.config import settings

logger = logging.getLogger(__name__)

# Configure the Gemini client
genai.configure(api_key=settings.GEMINI_API_KEY)


def generate_embedding(text: str) -> list[float]:
    """
    Generate an embedding vector for a single text string.

    Args:
        text: The text to embed.

    Returns:
        A list of floats representing the embedding vector.

    Raises:
        RuntimeError: If the embedding API call fails.
    """
    try:
        result = genai.embed_content(
            model=settings.EMBEDDING_MODEL,
            content=text,
            task_type="retrieval_document",
        )
        return result["embedding"]
    except Exception as e:
        logger.error(f"Embedding generation failed: {e}")
        raise RuntimeError(f"Failed to generate embedding: {e}") from e


def generate_query_embedding(query: str) -> list[float]:
    """
    Generate an embedding vector optimized for query/retrieval.

    Uses task_type='retrieval_query' for better search performance.

    Args:
        query: The search query to embed.

    Returns:
        A list of floats representing the query embedding vector.
    """
    try:
        result = genai.embed_content(
            model=settings.EMBEDDING_MODEL,
            content=query,
            task_type="retrieval_query",
        )
        return result["embedding"]
    except Exception as e:
        logger.error(f"Query embedding generation failed: {e}")
        raise RuntimeError(f"Failed to generate query embedding: {e}") from e


def generate_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for a batch of texts.

    The Gemini API supports batch embedding natively, which is more efficient
    than calling generate_embedding() in a loop.

    Args:
        texts: List of texts to embed.

    Returns:
        List of embedding vectors, one per input text.
    """
    if not texts:
        return []

    try:
        result = genai.embed_content(
            model=settings.EMBEDDING_MODEL,
            content=texts,
            task_type="retrieval_document",
        )
        embeddings = result["embedding"]
        logger.info(f"Generated {len(embeddings)} embeddings in batch")
        return embeddings
    except Exception as e:
        logger.error(f"Batch embedding generation failed: {e}")
        raise RuntimeError(f"Failed to generate batch embeddings: {e}") from e
