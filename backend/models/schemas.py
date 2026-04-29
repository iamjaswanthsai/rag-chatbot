"""
Pydantic models for request/response schemas used across the RAG Chatbot API.
"""

from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Optional


# ---------------------------------------------------------------------------
# Document / Ingestion Schemas
# ---------------------------------------------------------------------------

class ChunkMetadata(BaseModel):
    """Metadata attached to each text chunk stored in the vector database."""
    source_file: str = Field(..., description="Original filename of the uploaded document")
    page_number: Optional[int] = Field(None, description="Page number (for PDFs)")
    section_header: Optional[str] = Field(None, description="Nearest section header, if detected")
    chunk_index: int = Field(..., description="Sequential index of this chunk within the document")
    total_chunks: int = Field(..., description="Total number of chunks from this document")


class DocumentChunk(BaseModel):
    """A single chunk of text with its metadata."""
    text: str = Field(..., description="The chunk text content")
    metadata: ChunkMetadata


class UploadResponse(BaseModel):
    """Response returned after a successful document upload."""
    filename: str
    num_chunks: int
    message: str = "Document processed and indexed successfully"


# ---------------------------------------------------------------------------
# Chat / Query Schemas
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    """Incoming chat request from the user."""
    query: str = Field(..., min_length=1, max_length=2000, description="User's question")
    conversation_history: list[ChatMessage] = Field(
        default_factory=list,
        description="Previous messages in the conversation for context"
    )


class ChatMessage(BaseModel):
    """A single message in the conversation."""
    role: str = Field(..., pattern="^(user|assistant)$", description="Either 'user' or 'assistant'")
    content: str


class SourceCitation(BaseModel):
    """A source citation for a retrieved chunk used in the answer."""
    source_file: str
    page_number: Optional[int] = None
    section_header: Optional[str] = None
    snippet: str = Field(..., description="Relevant excerpt from the source")
    relevance_score: float = Field(..., ge=0.0, le=1.0, description="Relevance score from retrieval")


class ChatResponse(BaseModel):
    """Response from the RAG pipeline."""
    answer: str = Field(..., description="Generated answer grounded in retrieved documents")
    citations: list[SourceCitation] = Field(default_factory=list, description="Source citations")
    retrieval_time_ms: float = Field(..., description="Time spent on retrieval in milliseconds")
    generation_time_ms: float = Field(..., description="Time spent on LLM generation in milliseconds")
    total_time_ms: float = Field(..., description="Total end-to-end latency in milliseconds")
    chunks_retrieved: int = Field(..., description="Number of chunks initially retrieved")
    chunks_after_rerank: int = Field(..., description="Number of chunks after re-ranking")


# ---------------------------------------------------------------------------
# Evaluation Schemas
# ---------------------------------------------------------------------------

class EvalQuestion(BaseModel):
    """A single evaluation question with an expected answer."""
    question: str
    expected_answer: str
    relevant_source: Optional[str] = None


class EvalResult(BaseModel):
    """Result of evaluating a single question."""
    question: str
    generated_answer: str
    expected_answer: str
    faithfulness_score: float = Field(..., ge=0.0, le=1.0)
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    retrieval_precision: float = Field(..., ge=0.0, le=1.0)
    latency_ms: float


class EvalSummary(BaseModel):
    """Summary of a full evaluation run."""
    total_questions: int
    avg_faithfulness: float
    avg_relevance: float
    avg_retrieval_precision: float
    avg_latency_ms: float
    results: list[EvalResult]


# ---------------------------------------------------------------------------
# General
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    documents_indexed: int = 0
    total_chunks: int = 0


# Rebuild models that have forward references
ChatRequest.model_rebuild()
