"""
scraper.py

Collects public company profile data (name, industry, employee count,
description, tech stack signals) that feeds the rest of the pipeline.

Two modes:
  - live: fetches a company's public website with requests + BeautifulSoup
    and pulls out meta description / visible text as a lightweight profile.
  - offline: if the target site can't be reached (no network, blocked,
    rate-limited, or you're just developing locally), falls back to a
    small local sample dataset so the rest of the pipeline still has
    realistic data to work with.

In production you'd likely combine this with a paid firmographic API
(Clearbit, Crunchbase, BuiltWith for tech stack) rather than scraping raw
HTML -- this module is written so `fetch_company_profile()` is the single
seam to swap in a real provider.
"""

import json
import re
from datetime import datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

import config

SAMPLE_DATA_PATH = Path(__file__).parent / "data" / "sample_companies.json"


def _load_offline_sample(domain: str) -> dict | None:
    if not SAMPLE_DATA_PATH.exists():
        return None
    with open(SAMPLE_DATA_PATH) as f:
        samples = json.load(f)
    return next((s for s in samples if s["domain"] == domain), None)


def _parse_html_profile(html: str, domain: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")

    title = soup.title.string.strip() if soup.title and soup.title.string else domain
    meta_desc_tag = soup.find("meta", attrs={"name": "description"})
    description = meta_desc_tag["content"].strip() if meta_desc_tag and meta_desc_tag.get("content") else ""

    if not description:
        first_p = soup.find("p")
        description = first_p.get_text(strip=True) if first_p else ""

    body_text = soup.get_text(" ", strip=True).lower()
    tech_signals = []
    for tech in ["react", "salesforce", "hubspot", "shopify", "aws", "kubernetes", "stripe", "segment"]:
        if tech in body_text:
            tech_signals.append(tech)

    employee_count = None
    match = re.search(r"(\d{1,4})\+?\s+employees", body_text)
    if match:
        employee_count = int(match.group(1))

    return {
        "name": title,
        "domain": domain,
        "industry": None,
        "employee_count": employee_count,
        "description": description[:500],
        "tech_stack": ", ".join(tech_signals),
        "raw_profile": body_text[:3000],
        "scraped_at": datetime.now().isoformat(),
    }


def fetch_company_profile(domain: str) -> dict:
    """
    Fetch and parse a single company's public profile. Falls back to a
    local sample dataset if the live fetch fails, so the pipeline is
    fully runnable offline during development.
    """
    url = domain if domain.startswith("http") else f"https://{domain}"
    headers = {"User-Agent": config.SCRAPE_USER_AGENT}

    try:
        resp = requests.get(url, headers=headers, timeout=config.SCRAPE_TIMEOUT_SECONDS)
        resp.raise_for_status()
        return _parse_html_profile(resp.text, domain)
    except Exception:
        offline = _load_offline_sample(domain)
        if offline:
            offline = dict(offline)
            offline["scraped_at"] = datetime.now().isoformat()
            return offline

        # Last resort: return a minimal stub so downstream stages don't break.
        return {
            "name": domain,
            "domain": domain,
            "industry": "Unknown",
            "employee_count": None,
            "description": "",
            "tech_stack": "",
            "raw_profile": "",
            "scraped_at": datetime.now().isoformat(),
        }


def fetch_company_profiles(domains: list[str]) -> list[dict]:
    return [fetch_company_profile(d) for d in domains]
