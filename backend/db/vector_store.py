"""
Vector Store Service.

ChromaDB wrapper providing document storage, retrieval, and management.
Handles embedding persistence and semantic similarity search.
"""

from __future__ import annotations

import logging
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from backend.config import settings

logger = logging.getLogger(__name__)


class VectorStore:
    """
    ChromaDB-backed vector store for document chunks.

    Provides methods for adding, querying, and managing document embeddings
    with associated metadata.
    """

    COLLECTION_NAME = "rag_documents"

    def __init__(self):
        """Initialize the ChromaDB persistent client."""
        self._client = chromadb.PersistentClient(
            path=str(settings.CHROMA_DB_DIR),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # Use cosine similarity
        )
        logger.info(
            f"Vector store initialized. Collection '{self.COLLECTION_NAME}' "
            f"has {self._collection.count()} documents."
        )

    @property
    def count(self) -> int:
        """Return the total number of chunks in the store."""
        return self._collection.count()

    def add_documents(
        self,
        ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
    ) -> None:
        """
        Add document chunks with their embeddings and metadata to the store.

        Args:
            ids: Unique IDs for each chunk.
            texts: The text content of each chunk.
            embeddings: Pre-computed embedding vectors.
            metadatas: Metadata dicts for each chunk.
        """
        self._collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        logger.info(f"Added {len(ids)} chunks to vector store")

    def query(
        self,
        query_embedding: list[float],
        n_results: int = 20,
        where_filter: Optional[dict] = None,
    ) -> dict:
        """
        Perform semantic similarity search.

        Args:
            query_embedding: The query embedding vector.
            n_results: Number of results to return.
            where_filter: Optional metadata filter (ChromaDB where clause).

        Returns:
            Dict with keys: 'ids', 'documents', 'metadatas', 'distances'.
        """
        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results, self._collection.count()),
        }
        if where_filter:
            kwargs["where"] = where_filter

        results = self._collection.query(**kwargs)

        return {
            "ids": results["ids"][0] if results["ids"] else [],
            "documents": results["documents"][0] if results["documents"] else [],
            "metadatas": results["metadatas"][0] if results["metadatas"] else [],
            "distances": results["distances"][0] if results["distances"] else [],
        }

    def get_all_documents(self) -> dict:
        """Retrieve all stored documents and their metadata."""
        if self._collection.count() == 0:
            return {"ids": [], "documents": [], "metadatas": []}

        results = self._collection.get(
            include=["documents", "metadatas"],
        )
        return results

    def get_unique_sources(self) -> list[str]:
        """Get a list of unique source filenames in the store."""
        all_docs = self.get_all_documents()
        sources = set()
        for meta in all_docs.get("metadatas", []):
            if meta and "source_file" in meta:
                sources.add(meta["source_file"])
        return sorted(sources)

    def delete_by_source(self, source_file: str) -> int:
        """
        Delete all chunks from a specific source file.

        Args:
            source_file: The filename to delete chunks for.

        Returns:
            Number of chunks deleted.
        """
        # Get IDs of chunks from this source
        all_docs = self.get_all_documents()
        ids_to_delete = [
            doc_id
            for doc_id, meta in zip(all_docs["ids"], all_docs["metadatas"])
            if meta.get("source_file") == source_file
        ]

        if ids_to_delete:
            self._collection.delete(ids=ids_to_delete)
            logger.info(f"Deleted {len(ids_to_delete)} chunks from '{source_file}'")

        return len(ids_to_delete)

    def reset(self) -> None:
        """Delete the entire collection and recreate it. Use with caution."""
        self._client.delete_collection(self.COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.warning("Vector store has been reset.")


# Singleton instance
vector_store = VectorStore()
