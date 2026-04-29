"""
Upload Router.

Handles document upload, parsing, chunking, embedding, and indexing.
"""

from __future__ import annotations

import uuid
import logging
import shutil
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException

from backend.config import settings
from backend.models.schemas import UploadResponse
from backend.services.ingestion import ingest_document
from backend.services.embedding import generate_embeddings_batch
from backend.db.vector_store import vector_store
from backend.services.retrieval import bm25_index

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["upload"])

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown", ".docx"}


@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a document for indexing.

    Supported formats: PDF, TXT, MD, DOCX.

    Pipeline:
        1. Save uploaded file to disk
        2. Parse and chunk the document
        3. Generate embeddings for all chunks
        4. Store chunks + embeddings in ChromaDB
        5. Update BM25 index
    """
    # Validate file extension
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    # Save the file
    file_path = settings.UPLOAD_DIR / file.filename
    try:
        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}")

    # Parse and chunk
    try:
        chunks = ingest_document(file_path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Ingestion failed for '{file.filename}': {e}")
        raise HTTPException(status_code=500, detail=f"Document processing failed: {e}")

    if not chunks:
        raise HTTPException(status_code=400, detail="No content could be extracted from the document.")

    # Generate embeddings
    try:
        texts = [chunk.text for chunk in chunks]
        embeddings = generate_embeddings_batch(texts)
    except Exception as e:
        logger.error(f"Embedding generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {e}")

    # Store in vector database
    chunk_ids = [f"{file.filename}_{uuid.uuid4().hex[:8]}" for _ in chunks]
    metadatas = [
        {k: v for k, v in chunk.metadata.model_dump().items() if v is not None}
        for chunk in chunks
    ]

    try:
        vector_store.add_documents(
            ids=chunk_ids,
            texts=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
    except Exception as e:
        logger.error(f"Vector store insertion failed: {e}")
        raise HTTPException(status_code=500, detail=f"Indexing failed: {e}")

    # Update BM25 index
    bm25_docs = [
        {"id": cid, "text": text, "metadata": meta}
        for cid, text, meta in zip(chunk_ids, texts, metadatas)
    ]
    bm25_index.add_documents(bm25_docs)

    logger.info(f"Successfully indexed '{file.filename}': {len(chunks)} chunks")

    return UploadResponse(
        filename=file.filename,
        num_chunks=len(chunks),
        message=f"Successfully processed and indexed '{file.filename}' ({len(chunks)} chunks)",
    )


@router.get("/documents")
async def list_documents():
    """List all indexed documents."""
    sources = vector_store.get_unique_sources()
    return {
        "documents": sources,
        "total_chunks": vector_store.count,
    }


@router.delete("/documents/{filename}")
async def delete_document(filename: str):
    """Delete all chunks for a specific document."""
    deleted = vector_store.delete_by_source(filename)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found")

    # Clean up uploaded file
    file_path = settings.UPLOAD_DIR / filename
    if file_path.exists():
        file_path.unlink()

    return {"message": f"Deleted {deleted} chunks from '{filename}'"}
