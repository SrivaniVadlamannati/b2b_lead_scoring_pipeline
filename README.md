# B2B Lead Scoring & Enrichment Pipeline

An automated pipeline that scrapes/collects B2B company profiles, embeds
them as vectors, semantically matches them against a catalog of service
offerings using Pinecone, and scores each match with a predictive ML model
-- all orchestrated on a schedule via n8n with zero manual intervention.

## How it's put together

```
b2b-lead-scoring-pipeline/
├── scraper.py            # Company profile collection (live scrape + offline fallback)
├── embeddings.py         # Text -> vector embeddings (local by default, OpenAI optional)
├── vector_store.py       # Pinecone wrapper with local in-memory fallback
├── semantic_match.py     # Vector similarity matching: company -> service offerings
├── llm_profile.py        # LangChain-based rationale generation (RAG-style summary)
├── ml_scoring.py         # scikit-learn logistic regression: purchase-probability scoring
├── pipeline.py           # Orchestrates all of the above end-to-end
├── api.py                # Flask API so n8n can trigger the pipeline remotely
├── database.py           # SQLite storage for companies, matches, and scores
├── n8n/lead_pipeline_workflow.json   # n8n workflow: schedule -> run pipeline -> fetch results
├── data/
│   ├── sample_companies.json     # offline fallback data if a live scrape fails
│   └── service_offerings.json    # the service catalog companies get matched against
├── requirements.txt
└── .env.example
```

**Data flow:**
`scraper.py` collects a company profile → `embeddings.py` turns it into a
vector → `vector_store.py` stores it in Pinecone (or a local in-memory
index if you don't have a Pinecone key yet) → `semantic_match.py` finds
the closest service offerings by cosine similarity → `ml_scoring.py`
predicts a purchase probability for each match → everything lands in
SQLite via `database.py`. `llm_profile.py` optionally adds a one-line,
LangChain-generated rationale explaining the match.

**Why it runs without any API keys:** every external dependency
(Pinecone, OpenAI) has a local fallback baked in (`config.py` checks for
the relevant key and switches implementations automatically), so you can
develop, test, and demo the whole thing for free, then flip it to live
services by filling in `.env`.

## Local setup (macOS)

```bash
cd b2b-lead-scoring-pipeline
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Leave `.env` blank to run entirely on local fallbacks, or fill in
`PINECONE_API_KEY` / `OPENAI_API_KEY` to use the real services.

## Running it

**1. Run the pipeline once, end-to-end, from the command line:**
```bash
python pipeline.py
```
This scrapes/loads 8 sample companies, embeds and indexes them, matches
each to a service offering, scores the match, and prints the results as
JSON.

**2. Train (or retrain) the ML scoring model on its own:**
```bash
python -c "import ml_scoring; print(ml_scoring.train_model())"
```

**3. Run the API so it can be triggered remotely (by n8n, curl, etc.):**
```bash
python api.py
# API now listening on http://127.0.0.1:5001
```

Trigger a full pipeline run over HTTP:
```bash
curl -X POST http://127.0.0.1:5001/api/run-pipeline \
  -H "Content-Type: application/json" \
  -d '{"with_rationale": true}'
```

Get the current leaderboard:
```bash
curl http://127.0.0.1:5001/api/leaderboard
```

## API endpoints

| Method | Path                  | Description                              |
|--------|-----------------------|-------------------------------------------|
| POST   | `/api/run-pipeline`   | Run scrape → embed → match → score        |
| GET    | `/api/leaderboard`    | Companies ranked by purchase probability   |
| GET    | `/api/companies`      | All collected company profiles            |
| POST   | `/api/train-model`    | Retrain the ML scoring model               |
| GET    | `/health`             | Health check                               |

## Wiring up n8n automation

1. Install n8n (`npm install -g n8n`, or use n8n Cloud) and run `n8n start`.
2. In the n8n editor: **Import from File** → select
   `n8n/lead_pipeline_workflow.json`.
3. Make sure `python api.py` is running locally (or update the URLs in
   the workflow's HTTP Request nodes to point at wherever you deploy
   `api.py`).
4. The imported workflow runs on a 6-hour schedule, calls
   `/api/run-pipeline`, checks whether new matches were found, and pulls
   the updated leaderboard. Adjust the schedule interval or add a
   Slack/email notification node as needed.
5. Toggle the workflow **Active** in n8n once you're happy with it.

## Using real Pinecone / OpenAI instead of local fallbacks

- **Pinecone:** create an account, get an API key, set `PINECONE_API_KEY`
  in `.env`. `vector_store.py` will automatically switch from the local
  in-memory index to a real Pinecone serverless index on next run.
- **OpenAI embeddings/LLM:** set `OPENAI_API_KEY` in `.env` and uncomment
  `openai` in `requirements.txt`. `embeddings.py` and `llm_profile.py`
  both switch to real API calls automatically once the key is present.

## Uploading to GitHub

```bash
cd b2b-lead-scoring-pipeline
git init
git add .
git commit -m "Initial commit: B2B lead scoring and enrichment pipeline"

# create the repo on GitHub first, then:
git remote add origin https://github.com/<your-username>/b2b-lead-scoring-pipeline.git
git branch -M main
git push -u origin main
```

Or with the GitHub CLI:
```bash
gh repo create b2b-lead-scoring-pipeline --public --source=. --remote=origin --push
```

`.gitignore` already excludes `.env`, the local SQLite database, and the
pickled model file, so none of that gets committed.
