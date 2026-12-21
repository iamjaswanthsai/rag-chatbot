from backend.services.generation import (
    build_context_string,
    build_conversation_string,
    extract_citations,
    generate_response,
)


def _chunk(text="chunk body", **metadata):
    return {"text": text, "metadata": metadata}


def test_build_context_string_includes_source_page_section():
    context = build_context_string(
        [_chunk(source_file="doc.pdf", page_number=3, section_header="Intro")]
    )
    assert "[Passage 1 | Source: doc.pdf, Page: 3, Section: Intro]" in context
    assert "chunk body" in context


def test_build_context_string_defaults_unknown_source():
    context = build_context_string([_chunk()])
    assert "Source: unknown" in context


def test_build_conversation_string_empty_and_truncation():
    assert build_conversation_string([]) == ""
    history = [{"role": "user", "content": f"msg {i}"} for i in range(10)]
    rendered = build_conversation_string(history)
    assert "msg 9" in rendered
    assert "msg 0" not in rendered  # only the last 6 messages are kept


def test_extract_citations_truncates_snippet_and_keeps_score():
    chunk = _chunk(text="x" * 250, source_file="a.txt", page_number=None)
    chunk["relevance_score"] = 0.9
    (citation,) = extract_citations([chunk])
    assert citation.source_file == "a.txt"
    assert citation.snippet.endswith("...")
    assert len(citation.snippet) == 203
    assert citation.relevance_score == 0.9


def test_generate_response_without_chunks_asks_for_upload():
    answer, citations = generate_response("What is RAG?", [])
    assert "upload" in answer.lower()
    assert citations == []
