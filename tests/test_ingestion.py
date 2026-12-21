from pathlib import Path

import pytest

from backend.services.ingestion import (
    chunk_text,
    detect_nearest_header,
    parse_document,
    parse_text,
)


def test_chunk_text_short_text_is_single_chunk():
    assert chunk_text("hello world", chunk_size=512, chunk_overlap=50) == [
        ("hello world", 0)
    ]


def test_chunk_text_splits_long_text_into_multiple_chunks():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(6))
    chunks = chunk_text(text, chunk_size=300, chunk_overlap=30)
    assert len(chunks) > 1
    assert all(chunk.strip() for chunk, _ in chunks)
    # Every paragraph's marker survives somewhere in the chunks.
    joined = " ".join(chunk for chunk, _ in chunks)
    for i in range(6):
        assert f"Paragraph {i}." in joined


def test_detect_nearest_header_markdown():
    text = "# Introduction\n\nSome text.\n\n## Methods\n\nMore text here."
    pos = text.index("More text")
    assert detect_nearest_header(text, pos) == "Methods"


def test_detect_nearest_header_none_before_any_header():
    assert detect_nearest_header("plain text with no header", 0) is None


def test_parse_text_round_trip(tmp_path):
    path = tmp_path / "note.md"
    path.write_text("# Title\n\nBody text.", encoding="utf-8")
    pages = parse_text(path)
    assert pages == [{"text": "# Title\n\nBody text.", "page_number": None}]


def test_parse_document_rejects_unsupported_extension():
    with pytest.raises(ValueError, match="Unsupported file type"):
        parse_document(Path("archive.zip"))
