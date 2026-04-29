"""
Evaluation Router.

Provides endpoints to run evaluation benchmarks against the RAG pipeline
and return detailed metrics on retrieval and generation quality.
"""

from __future__ import annotations

import time
import json
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.services.retrieval import hybrid_retrieve
from backend.services.reranker import rerank_chunks
from backend.services.generation import generate_response, build_context_string
from backend.services.evaluation import (
    evaluate_faithfulness,
    evaluate_relevance,
    evaluate_retrieval_precision,
)
from backend.models.schemas import EvalResult, EvalSummary
from backend.db.vector_store import vector_store

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["evaluation"])

EVAL_DATA_PATH = Path(__file__).parent.parent.parent / "eval" / "test_questions.json"


class EvalRequest(BaseModel):
    """Request to run evaluation with optional custom questions."""
    questions: list[dict] = Field(
        default_factory=list,
        description="Custom eval questions. Each dict should have 'question' and 'expected_answer' keys.",
    )


@router.post("/evaluate", response_model=EvalSummary)
async def run_evaluation(request: EvalRequest = None):
    """
    Run a full evaluation of the RAG pipeline.

    If no custom questions are provided, uses the default evaluation dataset.
    For each question:
        1. Run the full RAG pipeline (retrieve → rerank → generate)
        2. Score faithfulness (is answer grounded in context?)
        3. Score relevance (does answer address the question?)
        4. Score retrieval precision (are retrieved chunks relevant?)
    """
    if vector_store.count == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed. Upload documents before running evaluation.",
        )

    # Load evaluation questions
    questions = []
    if request and request.questions:
        questions = request.questions
    elif EVAL_DATA_PATH.exists():
        with open(EVAL_DATA_PATH) as f:
            questions = json.load(f)
    else:
        raise HTTPException(
            status_code=400,
            detail="No evaluation questions provided and no default dataset found.",
        )

    results: list[EvalResult] = []

    for q in questions:
        question = q["question"]
        expected = q.get("expected_answer", "")

        start = time.perf_counter()

        # Run RAG pipeline
        try:
            retrieved = hybrid_retrieve(question)
            reranked = rerank_chunks(question, retrieved)
            answer, _ = generate_response(question, reranked)
        except Exception as e:
            logger.error(f"Eval pipeline failed for '{question}': {e}")
            results.append(EvalResult(
                question=question,
                generated_answer=f"ERROR: {e}",
                expected_answer=expected,
                faithfulness_score=0.0,
                relevance_score=0.0,
                retrieval_precision=0.0,
                latency_ms=0.0,
            ))
            continue

        latency = (time.perf_counter() - start) * 1000

        # Build context for faithfulness eval
        context = build_context_string(reranked)

        # Score metrics
        faith_score, _ = evaluate_faithfulness(context, answer)
        rel_score, _ = evaluate_relevance(question, answer)
        ret_precision = evaluate_retrieval_precision(
            question, [c["text"] for c in reranked]
        )

        results.append(EvalResult(
            question=question,
            generated_answer=answer,
            expected_answer=expected,
            faithfulness_score=round(faith_score, 3),
            relevance_score=round(rel_score, 3),
            retrieval_precision=round(ret_precision, 3),
            latency_ms=round(latency, 1),
        ))

        logger.info(
            f"Eval '{question[:50]}...' — faith={faith_score:.2f}, "
            f"rel={rel_score:.2f}, prec={ret_precision:.2f}, lat={latency:.0f}ms"
        )

    # Compute averages
    n = len(results)
    summary = EvalSummary(
        total_questions=n,
        avg_faithfulness=round(sum(r.faithfulness_score for r in results) / max(n, 1), 3),
        avg_relevance=round(sum(r.relevance_score for r in results) / max(n, 1), 3),
        avg_retrieval_precision=round(sum(r.retrieval_precision for r in results) / max(n, 1), 3),
        avg_latency_ms=round(sum(r.latency_ms for r in results) / max(n, 1), 1),
        results=results,
    )

    return summary
