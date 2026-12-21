from backend.services.retrieval import reciprocal_rank_fusion


def _doc(doc_id):
    return {"id": doc_id, "text": f"text-{doc_id}", "metadata": {}}


def test_rrf_empty_inputs():
    assert reciprocal_rank_fusion([], []) == []


def test_rrf_document_in_both_lists_ranks_first():
    semantic = [_doc("a"), _doc("b")]
    bm25 = [_doc("b"), _doc("c")]
    fused = reciprocal_rank_fusion(semantic, bm25)
    assert [d["id"] for d in fused][0] == "b"
    assert {d["id"] for d in fused} == {"a", "b", "c"}
    assert all("rrf_score" in d for d in fused)


def test_rrf_respects_weights_and_rank_order():
    # With semantic weight dominating, semantic rank 1 beats BM25 rank 1.
    fused = reciprocal_rank_fusion(
        [_doc("semantic-top")],
        [_doc("bm25-top")],
        semantic_weight=0.7,
        bm25_weight=0.3,
    )
    assert [d["id"] for d in fused] == ["semantic-top", "bm25-top"]
    assert fused[0]["rrf_score"] > fused[1]["rrf_score"]


def test_rrf_does_not_mutate_inputs():
    semantic = [_doc("a")]
    reciprocal_rank_fusion(semantic, [])
    assert "rrf_score" not in semantic[0]
