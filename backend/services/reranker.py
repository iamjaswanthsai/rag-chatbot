"""
Re-ranker Service.

Uses Google Gemini as a cross-encoder re-ranker to score the relevance
of retrieved chunks against the user query. This provides a second-pass
ranking that is more accurate than embedding similarity alone.
"""

from __future__ import annotations

import json
import logging

import google.generativeai as genai

from backend.config import settings

logger = logging.getLogger(__name__)

RERANK_PROMPT = """You are a relevance scoring system. Given a user query and a list of document passages, 
score each passage for its relevance to answering the query.

For each passage, output a relevance score between 0.0 and 1.0 where:
- 1.0 = Directly answers the query with specific, accurate information
- 0.7-0.9 = Contains highly relevant information that helps answer the query
- 0.4-0.6 = Contains somewhat relevant or tangentially related information
- 0.1-0.3 = Contains mostly irrelevant information with minor connections
- 0.0 = Completely irrelevant to the query

Respond ONLY with a JSON array of objects, one per passage, in the same order as provided:
[{{"index": 0, "score": 0.85, "reason": "brief reason"}}, ...]

User Query: {query}

Passages:
{passages}
"""


def rerank_chunks(
    query: str,
    chunks: list[dict],
    top_k: int = settings.TOP_K_RERANK,
) -> list[dict]:
    """
    Re-rank retrieved chunks using Gemini as a cross-encoder.

    This acts as a second-pass filter that uses the LLM's deeper understanding
    to score relevance more accurately than embedding cosine similarity alone.

    Args:
        query: The user's query.
        chunks: List of retrieved chunk dicts with 'text' and 'metadata'.
        top_k: Number of top chunks to keep after re-ranking.

    Returns:
        Top-k chunks sorted by relevance score, with 'relevance_score' added.
    """
    if not chunks:
        return []

    if len(chunks) <= top_k:
        # Not enough chunks to warrant re-ranking; assign default scores
        for i, chunk in enumerate(chunks):
            chunk["relevance_score"] = 1.0 - (i * 0.05)
        return chunks

    # Build the passages text for the prompt
    passages_text = ""
    for i, chunk in enumerate(chunks):
        passages_text += f"\n[Passage {i}]: {chunk['text'][:500]}\n"

    prompt = RERANK_PROMPT.format(query=query, passages=passages_text)

    try:
        model = genai.GenerativeModel(settings.RERANKER_MODEL)
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0.0,
                max_output_tokens=2048,
            ),
        )

        # Parse the JSON response
        response_text = response.text.strip()
        # Handle markdown code blocks in response
        if response_text.startswith("```"):
            response_text = response_text.split("```")[1]
            if response_text.startswith("json"):
                response_text = response_text[4:]
            response_text = response_text.strip()

        scores = json.loads(response_text)

        # Attach scores to chunks
        for score_entry in scores:
            idx = score_entry["index"]
            if 0 <= idx < len(chunks):
                chunks[idx]["relevance_score"] = float(score_entry["score"])
                chunks[idx]["rerank_reason"] = score_entry.get("reason", "")

        # Sort by relevance score descending and take top_k
        ranked = sorted(
            [c for c in chunks if "relevance_score" in c],
            key=lambda x: x["relevance_score"],
            reverse=True,
        )[:top_k]

        logger.info(
            f"Re-ranked {len(chunks)} chunks → top {len(ranked)} "
            f"(scores: {[round(c['relevance_score'], 2) for c in ranked]})"
        )
        return ranked

    except (json.JSONDecodeError, KeyError) as e:
        logger.warning(f"Failed to parse re-ranker response: {e}. Using original order.")
        # Fallback: use original order with default scores
        for i, chunk in enumerate(chunks[:top_k]):
            chunk["relevance_score"] = 1.0 - (i * 0.05)
        return chunks[:top_k]

    except Exception as e:
        logger.error(f"Re-ranking failed: {e}. Using original order.")
        for i, chunk in enumerate(chunks[:top_k]):
            chunk["relevance_score"] = 1.0 - (i * 0.05)
        return chunks[:top_k]
