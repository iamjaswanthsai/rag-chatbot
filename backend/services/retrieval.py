"""
Hybrid Retrieval Service.

Combines semantic search (ChromaDB) with keyword search (BM25) using
Reciprocal Rank Fusion (RRF) for improved retrieval quality.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Optional

from rank_bm25 import BM25Okapi

from backend.config import settings
from backend.db.vector_store import vector_store
from backend.services.embedding import generate_query_embedding

logger = logging.getLogger(__name__)


class BM25Index:
    """
    BM25 keyword search index built from document chunks.
    Persisted to disk for reuse across server restarts.
    """

    INDEX_FILE = settings.BM25_INDEX_DIR / "bm25_index.pkl"
    CORPUS_FILE = settings.BM25_INDEX_DIR / "corpus.pkl"

    def __init__(self):
        self._bm25: Optional[BM25Okapi] = None
        self._corpus: list[dict] = []  # List of {id, text, metadata}
        self._load_index()

    def _load_index(self):
        """Load persisted BM25 index from disk if available."""
        if self.INDEX_FILE.exists() and self.CORPUS_FILE.exists():
            try:
                with open(self.INDEX_FILE, "rb") as f:
                    self._bm25 = pickle.load(f)
                with open(self.CORPUS_FILE, "rb") as f:
                    self._corpus = pickle.load(f)
                logger.info(f"Loaded BM25 index with {len(self._corpus)} documents")
            except Exception as e:
                logger.warning(f"Failed to load BM25 index: {e}. Will rebuild.")
                self._bm25 = None
                self._corpus = []

    def _save_index(self):
        """Persist BM25 index to disk."""
        with open(self.INDEX_FILE, "wb") as f:
            pickle.dump(self._bm25, f)
        with open(self.CORPUS_FILE, "wb") as f:
            pickle.dump(self._corpus, f)

    def _tokenize(self, text: str) -> list[str]:
        """Simple whitespace + lowercase tokenization."""
        return text.lower().split()

    def build_index(self, documents: list[dict]):
        """
        Build or rebuild the BM25 index from a list of documents.

        Args:
            documents: List of dicts with 'id', 'text', and 'metadata' keys.
        """
        self._corpus = documents
        tokenized_corpus = [self._tokenize(doc["text"]) for doc in documents]
        self._bm25 = BM25Okapi(tokenized_corpus)
        self._save_index()
        logger.info(f"Built BM25 index with {len(documents)} documents")

    def add_documents(self, documents: list[dict]):
        """Add new documents and rebuild the index."""
        self._corpus.extend(documents)
        tokenized_corpus = [self._tokenize(doc["text"]) for doc in self._corpus]
        self._bm25 = BM25Okapi(tokenized_corpus)
        self._save_index()
        logger.info(f"Updated BM25 index, now has {len(self._corpus)} documents")

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        """
        Search the BM25 index for relevant documents.

        Args:
            query: The search query string.
            top_k: Number of top results to return.

        Returns:
            List of dicts with 'id', 'text', 'metadata', and 'score'.
        """
        if self._bm25 is None or not self._corpus:
            return []

        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)

        # Get top-k indices sorted by score descending
        scored_indices = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )[:top_k]

        results = []
        for idx, score in scored_indices:
            if score > 0:
                results.append({
                    **self._corpus[idx],
                    "score": float(score),
                })

        return results

    @property
    def size(self) -> int:
        return len(self._corpus)


# Singleton
bm25_index = BM25Index()


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

def reciprocal_rank_fusion(
    semantic_results: list[dict],
    bm25_results: list[dict],
    semantic_weight: float = settings.SEMANTIC_WEIGHT,
    bm25_weight: float = settings.BM25_WEIGHT,
    k: int = 60,
) -> list[dict]:
    """
    Combine semantic and BM25 results using Reciprocal Rank Fusion (RRF).

    RRF score = Σ (weight / (k + rank))

    This method is robust to different score distributions across retrieval
    methods and produces a unified ranking.

    Args:
        semantic_results: Results from vector similarity search.
        bm25_results: Results from BM25 keyword search.
        semantic_weight: Weight for semantic search results.
        bm25_weight: Weight for BM25 results.
        k: RRF constant (default 60 per original paper).

    Returns:
        Merged and re-ranked list of results.
    """
    rrf_scores: dict[str, float] = {}
    doc_map: dict[str, dict] = {}

    # Score semantic results
    for rank, doc in enumerate(semantic_results, start=1):
        doc_id = doc["id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + semantic_weight / (k + rank)
        doc_map[doc_id] = doc

    # Score BM25 results
    for rank, doc in enumerate(bm25_results, start=1):
        doc_id = doc["id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + bm25_weight / (k + rank)
        if doc_id not in doc_map:
            doc_map[doc_id] = doc

    # Sort by fused score
    sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)

    fused_results = []
    for doc_id in sorted_ids:
        result = doc_map[doc_id].copy()
        result["rrf_score"] = rrf_scores[doc_id]
        fused_results.append(result)

    return fused_results


# ---------------------------------------------------------------------------
# Main Hybrid Retrieval
# ---------------------------------------------------------------------------

def hybrid_retrieve(
    query: str,
    top_k: int = settings.TOP_K_RETRIEVAL,
) -> list[dict]:
    """
    Perform hybrid retrieval combining semantic search and BM25.

    Pipeline:
        1. Generate query embedding
        2. Semantic search via ChromaDB (top_k results)
        3. BM25 keyword search (top_k results)
        4. Fuse results with Reciprocal Rank Fusion

    Args:
        query: The user's search query.
        top_k: Number of candidates to retrieve from each method.

    Returns:
        Fused and ranked list of document chunks with scores.
    """
    # Step 1: Semantic search
    query_embedding = generate_query_embedding(query)
    semantic_raw = vector_store.query(query_embedding, n_results=top_k)

    semantic_results = []
    for i, doc_id in enumerate(semantic_raw["ids"]):
        semantic_results.append({
            "id": doc_id,
            "text": semantic_raw["documents"][i],
            "metadata": semantic_raw["metadatas"][i],
            "distance": semantic_raw["distances"][i],
        })

    # Step 2: BM25 search
    bm25_results = bm25_index.search(query, top_k=top_k)

    # Step 3: Reciprocal Rank Fusion
    fused = reciprocal_rank_fusion(semantic_results, bm25_results)

    logger.info(
        f"Hybrid retrieval: {len(semantic_results)} semantic + "
        f"{len(bm25_results)} BM25 → {len(fused)} fused results"
    )

    return fused
