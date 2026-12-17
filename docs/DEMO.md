# Live Demo Guide

## Local launch

Use Python 3.12 and Node 22.

```bash
python -m pip install -r requirements.txt
python -m alembic upgrade head
python app.py
```

In a second terminal:

```bash
cd frontend
npm ci
npm run dev
```

On a standard setup, the coordinated launcher can replace the two terminal commands:

```bash
python scripts/start_demo.py
```

Use `python scripts/start_demo.py --backend-only` for Jinja/API-only demonstrations.

Open `http://127.0.0.1:5173/app`.

The React development server proxies API calls to `http://127.0.0.1:8000`.

## Reset local demo state

```bash
python scripts/reset_demo.py --yes
```

This only resets the repository's default `monitoring.db` SQLite database. It refuses to act when `DATABASE_URL`
is set, preventing accidental changes to a configured external database.

## Smoke test

Start the backend first, then run:

```bash
python scripts/demo_smoke.py
```

The smoke test verifies health, model status, analytics, one real prediction, invalid-input handling, and batch CSV processing.
It does not require an API key or external LLM.

## 5–10 minute walkthrough

1. Open the dashboard and explain that live totals come from prediction logs.
2. Open Text Prediction.
3. Predict the positive, neutral, and negative examples from `examples/demo_sentiment.csv`.
4. Point out the prediction, confidence, decision source, model votes, latency, and optional token explanations.
5. Open Batch CSV Analysis and upload `examples/demo_sentiment.csv`.
6. Download the generated results and explain that batch distribution and row errors are real counts.
7. Open Prediction History and demonstrate search/filter/pagination.
8. Open Model Lab and clearly distinguish silver TextBlob metrics from human-labelled gold results.
9. Open Topic Monitor and create a topic, but note that live collection requires internet and protected ingestion credentials.
10. If credentials are not available, stop at topic setup and explain the worker/LLM limitation honestly.

## Honest backup procedure

If live topic collection or LLM features are unavailable:

- Keep the backend and React app running.
- Demonstrate text, CSV, history, analytics, and Model Lab.
- Explain that topic ingestion and agent features are optional and credential-gated.
- Do not claim a live LLM answer or external news collection was verified.
