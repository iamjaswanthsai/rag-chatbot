"""
Chat Router.

Handles the main RAG query pipeline:
Query → Hybrid Retrieval → Re-ranking → LLM Generation → Response with Citations.
"""

from __future__ import annotations

import time
import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.services.retrieval import hybrid_retrieve
from backend.services.reranker import rerank_chunks
from backend.services.generation import generate_response
from backend.models.schemas import ChatResponse
from backend.db.vector_store import vector_store

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["chat"])


class ChatInput(BaseModel):
    """Chat request body."""
    query: str = Field(..., min_length=1, max_length=2000)
    conversation_history: list[dict] = Field(default_factory=list)


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatInput):
    """
    Main RAG chat endpoint.

    Pipeline:
        1. Hybrid retrieval (semantic + BM25 + RRF)
        2. Re-rank retrieved chunks with Gemini cross-encoder
        3. Generate grounded response with citations
        4. Return answer + citations + performance metrics
    """
    if vector_store.count == 0:
        return ChatResponse(
            answer="No documents have been indexed yet. Please upload some documents first using the upload panel.",
            citations=[],
            retrieval_time_ms=0,
            generation_time_ms=0,
            total_time_ms=0,
            chunks_retrieved=0,
            chunks_after_rerank=0,
        )

    total_start = time.perf_counter()

    # Step 1: Hybrid Retrieval
    retrieval_start = time.perf_counter()
    try:
        retrieved_chunks = hybrid_retrieve(request.query)
    except Exception as e:
        logger.error(f"Retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {e}")

    chunks_retrieved = len(retrieved_chunks)
    retrieval_time = (time.perf_counter() - retrieval_start) * 1000

    # Step 2: Re-rank
    try:
        reranked_chunks = rerank_chunks(request.query, retrieved_chunks)
    except Exception as e:
        logger.warning(f"Re-ranking failed, using original order: {e}")
        reranked_chunks = retrieved_chunks[:5]

    chunks_after_rerank = len(reranked_chunks)

    # Step 3: Generate response
    generation_start = time.perf_counter()
    try:
        answer, citations = generate_response(
            query=request.query,
            chunks=reranked_chunks,
            conversation_history=request.conversation_history,
        )
    except Exception as e:
        logger.error(f"Generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Response generation failed: {e}")

    generation_time = (time.perf_counter() - generation_start) * 1000
    total_time = (time.perf_counter() - total_start) * 1000

    logger.info(
        f"Chat complete: retrieval={retrieval_time:.0f}ms, "
        f"generation={generation_time:.0f}ms, total={total_time:.0f}ms"
    )

    return ChatResponse(
        answer=answer,
        citations=citations,
        retrieval_time_ms=round(retrieval_time, 1),
        generation_time_ms=round(generation_time, 1),
        total_time_ms=round(total_time, 1),
        chunks_retrieved=chunks_retrieved,
        chunks_after_rerank=chunks_after_rerank,
    )
