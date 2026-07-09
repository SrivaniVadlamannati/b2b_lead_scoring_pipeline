"""
database.py

SQLite storage for the pipeline. Three tables:
  - companies: raw + enriched profile fields scraped/collected per company
  - matches: semantic-match results linking a company to a service offering
  - scores: ML-predicted purchase-likelihood scores, with history

Swap get_connection() for a real Postgres connection if you outgrow SQLite.
"""

import sqlite3
from contextlib import contextmanager
from pathlib import Path

import config

DB_PATH = Path(config.DB_PATH)


@contextmanager
def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(reset: bool = False):
    with get_connection() as conn:
        if reset:
            conn.executescript(
                """
                DROP TABLE IF EXISTS scores;
                DROP TABLE IF EXISTS matches;
                DROP TABLE IF EXISTS companies;
                """
            )
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS companies (
                company_id      INTEGER PRIMARY KEY AUTOINCREMENT,
                name            TEXT NOT NULL,
                domain          TEXT UNIQUE,
                industry        TEXT,
                employee_count  INTEGER,
                description     TEXT,
                tech_stack      TEXT,
                raw_profile     TEXT,
                scraped_at      TEXT,
                vector_id       TEXT
            );

            CREATE TABLE IF NOT EXISTS matches (
                match_id        INTEGER PRIMARY KEY AUTOINCREMENT,
                company_id      INTEGER NOT NULL REFERENCES companies(company_id),
                service_name    TEXT NOT NULL,
                similarity      REAL NOT NULL,
                matched_at      TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS scores (
                score_id        INTEGER PRIMARY KEY AUTOINCREMENT,
                company_id      INTEGER NOT NULL REFERENCES companies(company_id),
                service_name    TEXT NOT NULL,
                purchase_probability REAL NOT NULL,
                scored_at       TEXT NOT NULL
            );
            """
        )


def upsert_company(profile: dict) -> int:
    with get_connection() as conn:
        existing = conn.execute(
            "SELECT company_id FROM companies WHERE domain = ?", (profile["domain"],)
        ).fetchone()
        if existing:
            conn.execute(
                """UPDATE companies SET name=?, industry=?, employee_count=?, description=?,
                   tech_stack=?, raw_profile=?, scraped_at=? WHERE company_id=?""",
                (
                    profile["name"], profile["industry"], profile["employee_count"],
                    profile["description"], profile["tech_stack"], profile["raw_profile"],
                    profile["scraped_at"], existing["company_id"],
                ),
            )
            return existing["company_id"]

        cur = conn.execute(
            """INSERT INTO companies (name, domain, industry, employee_count, description,
               tech_stack, raw_profile, scraped_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                profile["name"], profile["domain"], profile["industry"], profile["employee_count"],
                profile["description"], profile["tech_stack"], profile["raw_profile"],
                profile["scraped_at"],
            ),
        )
        return cur.lastrowid


def set_vector_id(company_id: int, vector_id: str):
    with get_connection() as conn:
        conn.execute("UPDATE companies SET vector_id = ? WHERE company_id = ?", (vector_id, company_id))


def save_match(company_id: int, service_name: str, similarity: float):
    from datetime import datetime

    with get_connection() as conn:
        conn.execute(
            "INSERT INTO matches (company_id, service_name, similarity, matched_at) VALUES (?, ?, ?, ?)",
            (company_id, service_name, similarity, datetime.now().isoformat()),
        )


def save_score(company_id: int, service_name: str, probability: float):
    from datetime import datetime

    with get_connection() as conn:
        conn.execute(
            "INSERT INTO scores (company_id, service_name, purchase_probability, scored_at) VALUES (?, ?, ?, ?)",
            (company_id, service_name, probability, datetime.now().isoformat()),
        )


def get_all_companies() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM companies").fetchall()
        return [dict(r) for r in rows]


def get_leaderboard(limit: int = 25) -> list[dict]:
    """Top companies ranked by their best purchase_probability across services."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT c.company_id, c.name, c.domain, c.industry, c.employee_count,
                   s.service_name, s.purchase_probability, s.scored_at
            FROM scores s
            JOIN companies c ON c.company_id = s.company_id
            WHERE s.score_id IN (
                SELECT MAX(score_id) FROM scores GROUP BY company_id, service_name
            )
            ORDER BY s.purchase_probability DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


if __name__ == "__main__":
    init_db(reset=True)
    print(f"Database initialized at {DB_PATH}")
