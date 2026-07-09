"""
config.py

Central place for environment configuration. Every external dependency
(Pinecone, OpenAI) is optional: if the API key isn't set, the rest of the
pipeline automatically falls back to a local implementation so you can
develop and test the whole thing without paid API access. Fill in real
keys in a `.env` file (copy `.env.example`) once you're ready to go live.
"""

import os
from dotenv import load_dotenv

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT", "us-east-1")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "b2b-lead-profiles")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

USE_REAL_PINECONE = bool(PINECONE_API_KEY)
USE_REAL_LLM = bool(OPENAI_API_KEY)

DB_PATH = os.getenv("DB_PATH", "data/leads.db")

SCRAPE_TIMEOUT_SECONDS = 10
SCRAPE_USER_AGENT = "Mozilla/5.0 (compatible; LeadEnrichmentBot/1.0)"
