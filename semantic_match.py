"""
semantic_match.py

Matches a company profile to the service offerings it's most likely to
need, using vector similarity over the embeddings produced in
embeddings.py and stored via vector_store.py.

Service offering vectors are indexed once (they change rarely); company
vectors are indexed as they're scraped/enriched. Matching a company is
then just a nearest-neighbor query against the offerings' vectors.
"""

import json
from pathlib import Path

from embeddings import embed_text
from vector_store import get_vector_store

SERVICES_PATH = Path(__file__).parent / "data" / "service_offerings.json"

_SERVICE_VECTOR_PREFIX = "service::"


def load_service_offerings() -> list[dict]:
    with open(SERVICES_PATH) as f:
        return json.load(f)


def index_service_offerings():
    """Embed and store every service offering so companies can be matched against them."""
    store = get_vector_store()
    services = load_service_offerings()
    for svc in services:
        vector = embed_text(f"{svc['service_name']} {svc['description']}")
        store.upsert(f"{_SERVICE_VECTOR_PREFIX}{svc['service_name']}", vector, metadata=svc)
    return services


def match_company_to_services(company_vector: list[float], top_k: int = 3) -> list[dict]:
    """Return the top_k service offerings most semantically similar to a company's profile vector."""
    store = get_vector_store()
    results = store.query(company_vector, top_k=top_k)
    matches = []
    for r in results:
        if not r["id"].startswith(_SERVICE_VECTOR_PREFIX):
            continue
        matches.append(
            {
                "service_name": r["metadata"].get("service_name", r["id"].replace(_SERVICE_VECTOR_PREFIX, "")),
                "similarity": round(r["score"], 4),
            }
        )
    return matches
