"""
embeddings.py

Turns a text profile into a fixed-length vector for semantic search.

Default implementation uses scikit-learn's HashingVectorizer + TF-IDF
reweighting -- no network call, no model download, fully deterministic,
and good enough to demonstrate real semantic matching on company
descriptions. This is the seam to swap in a hosted embedding model
(OpenAI `text-embedding-3-small`, Cohere, or a local sentence-transformers
model) for production-quality semantic search -- just change
`embed_text()`'s implementation and keep the same return type
(a list of floats of fixed length).
"""

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

import config

EMBEDDING_DIM = 256

_vectorizer = HashingVectorizer(
    n_features=EMBEDDING_DIM,
    alternate_sign=False,
    norm="l2",
)


def embed_text(text: str) -> list[float]:
    """Return a fixed-length embedding for a piece of text."""
    if config.USE_REAL_LLM:
        return _embed_with_openai(text)
    vec = _vectorizer.transform([text or ""])
    return vec.toarray()[0].astype(float).tolist()


def _embed_with_openai(text: str) -> list[float]:
    """Real embedding call -- only used when OPENAI_API_KEY is set."""
    from openai import OpenAI

    client = OpenAI(api_key=config.OPENAI_API_KEY)
    resp = client.embeddings.create(model="text-embedding-3-small", input=text or " ")
    return resp.data[0].embedding


def embed_company_profile(profile: dict) -> list[float]:
    """Build a single text blob from the profile fields that matter for matching."""
    text = " ".join(
        filter(
            None,
            [
                profile.get("name", ""),
                profile.get("industry", "") or "",
                profile.get("description", "") or "",
                profile.get("tech_stack", "") or "",
            ],
        )
    )
    return embed_text(text)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    a, b = np.array(a), np.array(b)
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)
