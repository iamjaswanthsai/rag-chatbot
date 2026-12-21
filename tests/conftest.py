"""Offline test setup.

The backend modules create their external clients at import time
(``genai.configure(...)`` in embedding.py, the ChromaDB ``vector_store``
singleton, the BM25 index singleton). Stub those third-party modules before
any ``backend`` import so unit tests of the pure logic run with no API key,
no network and no on-disk vector store.
"""

import sys
import types


def _install_stubs() -> None:
    # python-dotenv: config.py only needs load_dotenv()
    dotenv = types.ModuleType("dotenv")
    dotenv.load_dotenv = lambda *args, **kwargs: False
    sys.modules.setdefault("dotenv", dotenv)

    # google-generativeai
    genai = types.ModuleType("google.generativeai")
    genai.configure = lambda **kwargs: None
    genai.embed_content = lambda **kwargs: {"embedding": [0.0, 0.0, 0.0]}

    class _GenerativeModel:
        def __init__(self, *args, **kwargs):
            pass

        def generate_content(self, *args, **kwargs):  # pragma: no cover
            raise AssertionError("LLM must not be called in unit tests")

    genai.GenerativeModel = _GenerativeModel
    genai_types = types.SimpleNamespace(
        GenerationConfig=lambda **kwargs: kwargs,
    )
    genai.types = genai_types
    google = types.ModuleType("google")
    google.generativeai = genai
    sys.modules.setdefault("google", google)
    sys.modules.setdefault("google.generativeai", genai)

    # chromadb
    class _Collection:
        def count(self):
            return 0

        def add(self, **kwargs):
            pass

        def query(self, **kwargs):
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

        def get(self, **kwargs):
            return {"ids": [], "documents": [], "metadatas": []}

        def delete(self, **kwargs):
            pass

    class _Client:
        def __init__(self, *args, **kwargs):
            pass

        def get_or_create_collection(self, **kwargs):
            return _Collection()

        def delete_collection(self, *args, **kwargs):
            pass

    chromadb = types.ModuleType("chromadb")
    chromadb.PersistentClient = _Client
    chroma_config = types.ModuleType("chromadb.config")
    chroma_config.Settings = lambda **kwargs: kwargs
    chromadb.config = chroma_config
    sys.modules.setdefault("chromadb", chromadb)
    sys.modules.setdefault("chromadb.config", chroma_config)

    # rank-bm25
    rank_bm25 = types.ModuleType("rank_bm25")

    class _BM25Okapi:
        def __init__(self, corpus):
            self.corpus = corpus

        def get_scores(self, query_tokens):
            return [0.0] * len(self.corpus)

    rank_bm25.BM25Okapi = _BM25Okapi
    sys.modules.setdefault("rank_bm25", rank_bm25)


_install_stubs()
