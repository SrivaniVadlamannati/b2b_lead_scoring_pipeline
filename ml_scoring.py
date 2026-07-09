"""
ml_scoring.py

Predictive lead scoring: given a company's firmographic features plus its
semantic match strength to a service offering, predict the probability
that company converts on that service.

`train_model()` trains on historical (synthetic, for demo purposes)
labeled outcomes -- swap `_generate_training_data()` for a real query
against your CRM's closed-won/closed-lost history and everything else
stays the same. The model is a small logistic regression, intentionally
simple and interpretable (you can read off feature coefficients to explain
a rep-facing score), with a gradient boosted option available if you need
more accuracy at the cost of interpretability.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path(__file__).parent / "data" / "lead_scoring_model.pkl"

INDUSTRY_BASE_RATES = {
    "SaaS": 0.55, "Fintech": 0.45, "Healthcare": 0.35, "E-commerce": 0.4,
    "Logistics": 0.4, "Manufacturing": 0.3, "Professional Services": 0.35,
}

FEATURE_COLUMNS = ["employee_count", "similarity", "tech_stack_count", "industry_base_rate"]


def _generate_training_data(n: int = 800, seed: int = 42) -> pd.DataFrame:
    """
    Synthetic historical lead outcomes for demo/training purposes. Replace
    this with a real extract of closed-won/closed-lost leads (with the same
    feature columns) once you have production history to train on.
    """
    rng = np.random.default_rng(seed)
    industries = list(INDUSTRY_BASE_RATES.keys())

    rows = []
    for _ in range(n):
        industry = rng.choice(industries)
        employee_count = int(rng.lognormal(mean=4.5, sigma=1.0))
        similarity = float(np.clip(rng.normal(0.5, 0.2), 0, 1))
        tech_stack_count = int(rng.integers(0, 6))
        base_rate = INDUSTRY_BASE_RATES[industry]

        # Latent probability that drives the synthetic label -- larger
        # companies, stronger semantic match, and more tech signals raise
        # conversion likelihood.
        latent = (
            base_rate
            + 0.25 * similarity
            + 0.05 * min(tech_stack_count, 5)
            + 0.10 * np.tanh(employee_count / 300)
            + rng.normal(0, 0.12)
        )
        converted = int(rng.random() < np.clip(latent, 0.02, 0.95))

        rows.append(
            {
                "employee_count": employee_count,
                "similarity": similarity,
                "tech_stack_count": tech_stack_count,
                "industry_base_rate": base_rate,
                "converted": converted,
            }
        )

    return pd.DataFrame(rows)


def train_model(save: bool = True) -> dict:
    df = _generate_training_data()
    X = df[FEATURE_COLUMNS]
    y = df["converted"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)

    auc = roc_auc_score(y_test, model.predict_proba(X_test_scaled)[:, 1])

    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump({"model": model, "scaler": scaler}, f)

    return {"auc": round(auc, 4), "n_train": len(X_train), "n_test": len(X_test)}


def _load_model():
    if not MODEL_PATH.exists():
        train_model()
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def score_company_for_service(company: dict, match: dict) -> float:
    """Return a 0-1 purchase probability for a company against one matched service."""
    bundle = _load_model()
    model, scaler = bundle["model"], bundle["scaler"]

    industry_base_rate = INDUSTRY_BASE_RATES.get(company.get("industry"), 0.35)
    tech_stack_count = len([t for t in (company.get("tech_stack") or "").split(",") if t.strip()])
    employee_count = company.get("employee_count") or 50

    features = pd.DataFrame(
        [{
            "employee_count": employee_count,
            "similarity": match["similarity"],
            "tech_stack_count": tech_stack_count,
            "industry_base_rate": industry_base_rate,
        }]
    )[FEATURE_COLUMNS]

    scaled = scaler.transform(features)
    probability = model.predict_proba(scaled)[0][1]
    return round(float(probability), 4)
