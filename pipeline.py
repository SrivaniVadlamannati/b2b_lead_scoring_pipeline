"""
pipeline.py

End-to-end orchestration:
  1. scrape/collect company profiles (scraper.py)
  2. embed each profile and upsert into the vector store (embeddings.py, vector_store.py)
  3. semantically match each company to service offerings (semantic_match.py)
  4. score each match with the predictive ML model (ml_scoring.py)
  5. persist everything to SQLite (database.py)
  6. optionally attach a plain-language rationale via LangChain (llm_profile.py)

This is the module n8n's HTTP Request node calls (via api.py) to run the
whole thing on a schedule without manual intervention.
"""

import logging

import database
import ml_scoring
import scraper
from embeddings import embed_company_profile
from llm_profile import build_rationale
from semantic_match import index_service_offerings, match_company_to_services
from vector_store import get_vector_store

logging.basicConfig(level=logging.INFO, format="%(asctime)s [pipeline] %(message)s")
log = logging.getLogger("pipeline")

DEFAULT_DOMAINS = [
    "northwindanalytics.com",
    "cascadefintech.com",
    "vertexhealthsystems.com",
    "anchorlogisticsgroup.com",
    "silverlinemfg.com",
    "redwoodcommerce.com",
    "brightpathpartners.com",
    "nimbuscloudsystems.com",
]


def run_pipeline(domains: list[str] | None = None, top_k_matches: int = 2, with_rationale: bool = False) -> dict:
    domains = domains or DEFAULT_DOMAINS
    database.init_db()
    index_service_offerings()

    processed = 0
    results = []

    for domain in domains:
        profile = scraper.fetch_company_profile(domain)
        company_id = database.upsert_company(profile)

        vector = embed_company_profile(profile)
        vector_id = f"company::{company_id}"
        get_vector_store().upsert(vector_id, vector, metadata={"company_id": company_id, "name": profile["name"]})
        database.set_vector_id(company_id, vector_id)

        matches = match_company_to_services(vector, top_k=top_k_matches)

        for match in matches:
            database.save_match(company_id, match["service_name"], match["similarity"])
            probability = ml_scoring.score_company_for_service(profile, match)
            database.save_score(company_id, match["service_name"], probability)

            entry = {
                "company": profile["name"],
                "domain": domain,
                "service_name": match["service_name"],
                "similarity": match["similarity"],
                "purchase_probability": probability,
            }
            if with_rationale:
                entry["rationale"] = build_rationale(profile, match)

            results.append(entry)

        processed += 1
        log.info(f"Processed {profile['name']} ({domain}) -- {len(matches)} matches scored.")

    log.info(f"Pipeline run complete: {processed} companies processed, {len(results)} scored matches.")
    return {"companies_processed": processed, "matches_scored": len(results), "results": results}


if __name__ == "__main__":
    import json

    output = run_pipeline(with_rationale=True)
    print(json.dumps(output, indent=2))
