"""
vector_store.py

Thin wrapper that gives the rest of the pipeline a single interface --
`upsert(id, vector, metadata)` and `query(vector, top_k)` -- regardless of
whether it's backed by real Pinecone or a local in-memory index.

If PINECONE_API_KEY is set in the environment, PineconeStore talks to a
real Pinecone index. Otherwise LocalVectorStore keeps everything in memory
using numpy cosine similarity, so `pipeline.py` never has to know or care
which one it's using -- and the whole project runs and is testable without
a Pinecone account.
"""

import numpy as np

import config
from embeddings import cosine_similarity


class LocalVectorStore:
    """In-memory drop-in replacement for a Pinecone index."""

    def __init__(self):
        self._vectors: dict[str, list[float]] = {}
        self._metadata: dict[str, dict] = {}

    def upsert(self, vector_id: str, vector: list[float], metadata: dict | None = None):
        self._vectors[vector_id] = vector
        self._metadata[vector_id] = metadata or {}

    def query(self, vector: list[float], top_k: int = 5) -> list[dict]:
        scored = [
            {"id": vid, "score": cosine_similarity(vector, v), "metadata": self._metadata.get(vid, {})}
            for vid, v in self._vectors.items()
        ]
        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:top_k]

    def delete(self, vector_id: str):
        self._vectors.pop(vector_id, None)
        self._metadata.pop(vector_id, None)


class PineconeStore:
    """Real Pinecone-backed index. Only instantiated when an API key is present."""

    def __init__(self):
        from pinecone import Pinecone, ServerlessSpec

        self._client = Pinecone(api_key=config.PINECONE_API_KEY)
        existing = [idx["name"] for idx in self._client.list_indexes()]

        if config.PINECONE_INDEX_NAME not in existing:
            self._client.create_index(
                name=config.PINECONE_INDEX_NAME,
                dimension=256,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region=config.PINECONE_ENVIRONMENT),
            )
        self._index = self._client.Index(config.PINECONE_INDEX_NAME)

    def upsert(self, vector_id: str, vector: list[float], metadata: dict | None = None):
        self._index.upsert(vectors=[{"id": vector_id, "values": vector, "metadata": metadata or {}}])

    def query(self, vector: list[float], top_k: int = 5) -> list[dict]:
        result = self._index.query(vector=vector, top_k=top_k, include_metadata=True)
        return [{"id": m["id"], "score": m["score"], "metadata": m.get("metadata", {})} for m in result["matches"]]

    def delete(self, vector_id: str):
        self._index.delete(ids=[vector_id])


_store = None


def get_vector_store():
    """Singleton accessor -- returns the real Pinecone store if configured, else the local fallback."""
    global _store
    if _store is None:
        _store = PineconeStore() if config.USE_REAL_PINECONE else LocalVectorStore()
    return _store
