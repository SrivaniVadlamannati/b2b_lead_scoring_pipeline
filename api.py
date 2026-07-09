"""
api.py

Small Flask API that wraps the pipeline so it can be triggered remotely --
this is what the n8n workflow (n8n/lead_pipeline_workflow.json) calls on a
schedule via an HTTP Request node, instead of anyone having to run the
pipeline by hand.

Run with:  python api.py
Then n8n (or curl, or a browser) can hit http://127.0.0.1:5001/api/run-pipeline
"""

from flask import Flask, jsonify, request

import database
import ml_scoring
from pipeline import run_pipeline

app = Flask(__name__)


@app.route("/api/run-pipeline", methods=["POST"])
def api_run_pipeline():
    payload = request.get_json(silent=True) or {}
    domains = payload.get("domains")
    with_rationale = payload.get("with_rationale", False)

    result = run_pipeline(domains=domains, with_rationale=with_rationale)
    return jsonify(result)


@app.route("/api/leaderboard", methods=["GET"])
def api_leaderboard():
    limit = request.args.get("limit", default=25, type=int)
    return jsonify(database.get_leaderboard(limit=limit))


@app.route("/api/companies", methods=["GET"])
def api_companies():
    return jsonify(database.get_all_companies())


@app.route("/api/train-model", methods=["POST"])
def api_train_model():
    metrics = ml_scoring.train_model()
    return jsonify(metrics)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    database.init_db()
    app.run(port=5001, debug=True)
