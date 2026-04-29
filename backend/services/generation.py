"""
Generation Service.

Handles LLM response generation with grounded citations.
Uses Google Gemini with carefully crafted prompts to produce
answers that are faithful to the retrieved context.
"""

from __future__ import annotations

import logging

import google.generativeai as genai

from backend.config import settings
from backend.models.schemas import SourceCitation

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an expert AI assistant that answers questions based ONLY on the provided document context. 
Follow these rules strictly:

1. **Grounded Answers**: Base your answer ONLY on the information in the provided context passages. 
   Do NOT use any external knowledge or make assumptions beyond what the documents state.

2. **Citations**: When referencing information from a passage, cite it using the format [Source: filename, Page: N] 
   or [Source: filename] if no page number is available.

3. **Honesty**: If the provided context does not contain enough information to fully answer the question, 
   clearly state: "Based on the provided documents, I cannot fully answer this question because..."
   Then provide whatever partial information IS available in the context.

4. **Clarity**: Structure your response clearly. Use bullet points or numbered lists for multi-part answers.
   Keep language professional but accessible.

5. **No Hallucination**: Never invent facts, statistics, or claims not present in the context.
"""

QUERY_PROMPT = """Based on the following document context, answer the user's question.

--- CONTEXT START ---
{context}
--- CONTEXT END ---

{conversation_history}

User Question: {query}

Provide a thorough, well-structured answer with source citations:"""


def build_context_string(chunks: list[dict]) -> str:
    """
    Build a formatted context string from retrieved chunks for the LLM prompt.

    Args:
        chunks: List of chunk dicts with 'text' and 'metadata'.

    Returns:
        Formatted string with source attribution for each chunk.
    """
    context_parts = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        source = meta.get("source_file", "unknown")
        page = meta.get("page_number")
        section = meta.get("section_header")

        header = f"[Passage {i} | Source: {source}"
        if page:
            header += f", Page: {page}"
        if section:
            header += f", Section: {section}"
        header += "]"

        context_parts.append(f"{header}\n{chunk['text']}")

    return "\n\n".join(context_parts)


def build_conversation_string(history: list[dict]) -> str:
    """Format conversation history for the prompt."""
    if not history:
        return ""

    lines = ["Previous conversation:"]
    for msg in history[-6:]:  # Keep last 6 messages for context window management
        role = msg.get("role", "user").capitalize()
        content = msg.get("content", "")
        lines.append(f"{role}: {content}")

    return "\n".join(lines) + "\n"


def extract_citations(chunks: list[dict]) -> list[SourceCitation]:
    """
    Extract source citations from the retrieved chunks.

    Args:
        chunks: The re-ranked chunks used for generation.

    Returns:
        List of SourceCitation objects.
    """
    citations = []
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        citations.append(
            SourceCitation(
                source_file=meta.get("source_file", "unknown"),
                page_number=meta.get("page_number"),
                section_header=meta.get("section_header"),
                snippet=chunk["text"][:200] + "..." if len(chunk["text"]) > 200 else chunk["text"],
                relevance_score=chunk.get("relevance_score", 0.0),
            )
        )
    return citations


def generate_response(
    query: str,
    chunks: list[dict],
    conversation_history: list[dict] = None,
) -> tuple[str, list[SourceCitation]]:
    """
    Generate a grounded response using the LLM with retrieved context.

    Args:
        query: The user's question.
        chunks: Re-ranked document chunks to use as context.
        conversation_history: Optional previous conversation messages.

    Returns:
        Tuple of (answer_text, list_of_citations).

    Raises:
        RuntimeError: If the LLM call fails.
    """
    if not chunks:
        return (
            "I don't have any relevant documents to answer your question. "
            "Please upload some documents first, then try asking again.",
            [],
        )

    # Build the prompt
    context = build_context_string(chunks)
    history = build_conversation_string(conversation_history or [])

    prompt = QUERY_PROMPT.format(
        context=context,
        conversation_history=history,
        query=query,
    )

    try:
        model = genai.GenerativeModel(
            model_name=settings.GENERATION_MODEL,
            system_instruction=SYSTEM_PROMPT,
        )

        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0.2,  # Low temperature for factual grounding
                max_output_tokens=4096,
                top_p=0.95,
            ),
        )

        answer = response.text.strip()
        citations = extract_citations(chunks)

        logger.info(
            f"Generated response: {len(answer)} chars, {len(citations)} citations"
        )
        return answer, citations

    except Exception as e:
        logger.error(f"Generation failed: {e}")
        raise RuntimeError(f"Failed to generate response: {e}") from e
