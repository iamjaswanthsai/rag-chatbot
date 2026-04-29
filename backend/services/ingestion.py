"""
Document Ingestion Service.

Handles parsing of multiple document formats (PDF, DOCX, TXT, Markdown)
and splitting them into overlapping chunks with metadata preservation.
"""

from __future__ import annotations

import re
import logging
from pathlib import Path
from typing import Optional

from backend.config import settings
from backend.models.schemas import DocumentChunk, ChunkMetadata

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Document Parsers
# ---------------------------------------------------------------------------

def parse_pdf(file_path: Path) -> list[dict]:
    """
    Parse a PDF file into a list of page-level text blocks.
    Returns list of dicts with keys: 'text', 'page_number'.
    """
    import fitz  # PyMuPDF

    doc = fitz.open(str(file_path))
    pages = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:
            pages.append({"text": text, "page_number": page_num})
    doc.close()
    logger.info(f"Parsed PDF '{file_path.name}': {len(pages)} pages with content")
    return pages


def parse_docx(file_path: Path) -> list[dict]:
    """Parse a DOCX file into a single text block."""
    from docx import Document

    doc = Document(str(file_path))
    full_text = "\n".join(para.text for para in doc.paragraphs if para.text.strip())
    logger.info(f"Parsed DOCX '{file_path.name}': {len(full_text)} characters")
    return [{"text": full_text, "page_number": None}]


def parse_text(file_path: Path) -> list[dict]:
    """Parse a plain text or markdown file."""
    text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
    logger.info(f"Parsed text file '{file_path.name}': {len(text)} characters")
    return [{"text": text, "page_number": None}]


PARSERS = {
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".txt": parse_text,
    ".md": parse_text,
    ".markdown": parse_text,
}


def parse_document(file_path: Path) -> list[dict]:
    """
    Parse a document based on its file extension.

    Args:
        file_path: Path to the document file.

    Returns:
        List of dicts, each with 'text' and optionally 'page_number'.

    Raises:
        ValueError: If the file type is not supported.
    """
    ext = file_path.suffix.lower()
    parser = PARSERS.get(ext)
    if parser is None:
        supported = ", ".join(PARSERS.keys())
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {supported}")
    return parser(file_path)


# ---------------------------------------------------------------------------
# Section Header Detection
# ---------------------------------------------------------------------------

# Patterns for detecting section headers (Markdown-style and common conventions)
HEADER_PATTERNS = [
    re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE),           # Markdown headers
    re.compile(r"^([A-Z][A-Za-z\s]{2,60})$", re.MULTILINE),  # ALL-CAPS or Title Case lines
]


def detect_nearest_header(text: str, position: int) -> Optional[str]:
    """
    Find the nearest section header above a given character position in the text.
    Returns the header text or None if no header is found.
    """
    best_header = None
    best_pos = -1

    for pattern in HEADER_PATTERNS:
        for match in pattern.finditer(text):
            if match.start() <= position and match.start() > best_pos:
                best_pos = match.start()
                best_header = match.group(1).strip().rstrip("#").strip()

    return best_header


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_text(
    text: str,
    chunk_size: int = settings.CHUNK_SIZE,
    chunk_overlap: int = settings.CHUNK_OVERLAP,
) -> list[tuple[str, int]]:
    """
    Split text into overlapping chunks using a recursive character-splitting strategy.

    Strategy:
        1. Try to split on paragraph boundaries (double newlines).
        2. If a paragraph is too large, split on sentence boundaries.
        3. If a sentence is too large, split on word boundaries.

    Args:
        text: The input text to chunk.
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters between consecutive chunks.

    Returns:
        List of (chunk_text, start_char_position) tuples.
    """
    if len(text) <= chunk_size:
        return [(text, 0)]

    # Split into paragraphs first
    paragraphs = re.split(r"\n\s*\n", text)

    chunks: list[tuple[str, int]] = []
    current_chunk = ""
    current_pos = 0
    char_offset = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            char_offset += 2  # account for the split delimiter
            continue

        # If adding this paragraph exceeds chunk_size, finalize current chunk
        if current_chunk and len(current_chunk) + len(para) + 2 > chunk_size:
            chunks.append((current_chunk.strip(), current_pos))

            # Create overlap by keeping the tail of the current chunk
            if chunk_overlap > 0 and len(current_chunk) > chunk_overlap:
                overlap_text = current_chunk[-chunk_overlap:]
                current_chunk = overlap_text + "\n\n" + para
                current_pos = char_offset - chunk_overlap
            else:
                current_chunk = para
                current_pos = char_offset
        else:
            if not current_chunk:
                current_pos = char_offset
            current_chunk = (current_chunk + "\n\n" + para).strip() if current_chunk else para

        # If a single paragraph is still too large, split by sentences
        if len(current_chunk) > chunk_size:
            sentences = re.split(r"(?<=[.!?])\s+", current_chunk)
            current_chunk = ""
            sent_offset = current_pos

            for sent in sentences:
                if current_chunk and len(current_chunk) + len(sent) + 1 > chunk_size:
                    chunks.append((current_chunk.strip(), current_pos))
                    if chunk_overlap > 0 and len(current_chunk) > chunk_overlap:
                        current_chunk = current_chunk[-chunk_overlap:] + " " + sent
                    else:
                        current_chunk = sent
                    current_pos = sent_offset
                else:
                    if not current_chunk:
                        current_pos = sent_offset
                    current_chunk = (current_chunk + " " + sent).strip() if current_chunk else sent
                sent_offset += len(sent) + 1

        char_offset += len(para) + 2

    # Don't forget the last chunk
    if current_chunk.strip():
        chunks.append((current_chunk.strip(), current_pos))

    logger.info(f"Created {len(chunks)} chunks (size={chunk_size}, overlap={chunk_overlap})")
    return chunks


# ---------------------------------------------------------------------------
# Main Ingestion Pipeline
# ---------------------------------------------------------------------------

def ingest_document(file_path: Path) -> list[DocumentChunk]:
    """
    Full ingestion pipeline: parse document → chunk text → attach metadata.

    Args:
        file_path: Path to the uploaded document.

    Returns:
        List of DocumentChunk objects ready for embedding and storage.
    """
    # Step 1: Parse the document
    pages = parse_document(file_path)

    # Step 2: Combine all text (preserving page info) and chunk
    all_chunks: list[DocumentChunk] = []

    for page_data in pages:
        text = page_data["text"]
        page_number = page_data.get("page_number")

        raw_chunks = chunk_text(text)

        for idx, (chunk_text_content, char_pos) in enumerate(raw_chunks):
            if not chunk_text_content.strip():
                continue

            header = detect_nearest_header(text, char_pos)

            metadata = ChunkMetadata(
                source_file=file_path.name,
                page_number=page_number,
                section_header=header,
                chunk_index=len(all_chunks),
                total_chunks=0,  # Updated after all chunks are created
            )

            all_chunks.append(DocumentChunk(text=chunk_text_content, metadata=metadata))

    # Update total_chunks count
    total = len(all_chunks)
    for chunk in all_chunks:
        chunk.metadata.total_chunks = total

    logger.info(
        f"Ingested '{file_path.name}': {len(pages)} pages → {total} chunks"
    )
    return all_chunks
