"""
Evaluation Service.

Implements RAG evaluation metrics using LLM-as-judge:
- Faithfulness: Is the answer grounded in the retrieved context?
- Answer Relevance: Does the answer actually address the question?
- Retrieval Precision: Are the retrieved chunks relevant to the query?
"""

from __future__ import annotations

import json
import logging

import google.generativeai as genai

from backend.config import settings

logger = logging.getLogger(__name__)


FAITHFULNESS_PROMPT = """You are an evaluation judge. Determine if the given answer is FAITHFUL to the provided context.
A faithful answer only contains claims that can be verified from the context. It does NOT hallucinate or add external information.

Context:
{context}

Answer:
{answer}

Score the faithfulness from 0.0 to 1.0:
- 1.0 = Every claim in the answer is directly supported by the context
- 0.7-0.9 = Most claims are supported, minor inferences are reasonable
- 0.4-0.6 = Some claims are supported but others are not verifiable from context
- 0.1-0.3 = Most claims cannot be verified from the context
- 0.0 = The answer is entirely unsupported or contradicts the context

Respond with ONLY a JSON object: {{"score": <float>, "reason": "<brief explanation>"}}"""


RELEVANCE_PROMPT = """You are an evaluation judge. Determine if the given answer is RELEVANT to the user's question.
A relevant answer directly addresses what the user asked, not tangential information.

Question: {question}

Answer: {answer}

Score the relevance from 0.0 to 1.0:
- 1.0 = Perfectly addresses the question with complete information
- 0.7-0.9 = Addresses the main question with minor gaps
- 0.4-0.6 = Partially addresses the question
- 0.1-0.3 = Mostly off-topic with some relevant bits
- 0.0 = Completely irrelevant to the question

Respond with ONLY a JSON object: {{"score": <float>, "reason": "<brief explanation>"}}"""


RETRIEVAL_PRECISION_PROMPT = """You are an evaluation judge. Given a user question and a set of retrieved passages, 
determine what fraction of the passages are actually relevant to answering the question.

Question: {question}

Retrieved Passages:
{passages}

For each passage, output whether it is relevant (1) or not relevant (0).
Respond with ONLY a JSON object: {{"relevant_count": <int>, "total": <int>, "precision": <float>}}"""


def _call_eval_llm(prompt: str) -> dict:
    """Make an evaluation LLM call and parse the JSON response."""
    model = genai.GenerativeModel(settings.RERANKER_MODEL)
    response = model.generate_content(
        prompt,
        generation_config=genai.types.GenerationConfig(
            temperature=0.0,
            max_output_tokens=512,
        ),
    )

    text = response.text.strip()
    # Handle markdown code blocks
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()

    return json.loads(text)


def evaluate_faithfulness(context: str, answer: str) -> tuple[float, str]:
    """
    Evaluate how faithful the answer is to the provided context.

    Returns:
        Tuple of (score, reason).
    """
    try:
        prompt = FAITHFULNESS_PROMPT.format(context=context, answer=answer)
        result = _call_eval_llm(prompt)
        return float(result["score"]), result.get("reason", "")
    except Exception as e:
        logger.error(f"Faithfulness evaluation failed: {e}")
        return 0.0, f"Evaluation failed: {e}"


def evaluate_relevance(question: str, answer: str) -> tuple[float, str]:
    """
    Evaluate how relevant the answer is to the question.

    Returns:
        Tuple of (score, reason).
    """
    try:
        prompt = RELEVANCE_PROMPT.format(question=question, answer=answer)
        result = _call_eval_llm(prompt)
        return float(result["score"]), result.get("reason", "")
    except Exception as e:
        logger.error(f"Relevance evaluation failed: {e}")
        return 0.0, f"Evaluation failed: {e}"


def evaluate_retrieval_precision(question: str, passages: list[str]) -> float:
    """
    Evaluate the precision of retrieved passages for a given question.

    Returns:
        Precision score (0.0 to 1.0).
    """
    if not passages:
        return 0.0

    try:
        passages_text = "\n".join(
            f"[Passage {i+1}]: {p[:300]}" for i, p in enumerate(passages)
        )
        prompt = RETRIEVAL_PRECISION_PROMPT.format(
            question=question, passages=passages_text
        )
        result = _call_eval_llm(prompt)
        return float(result.get("precision", 0.0))
    except Exception as e:
        logger.error(f"Retrieval precision evaluation failed: {e}")
        return 0.0
