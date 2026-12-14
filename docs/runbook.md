# Runbook — Setup, Execution, Testing & Troubleshooting

## 1. Prerequisites
- Python **3.11** (tested on `3.11.9`)
- Docker Desktop (for `postgres:16-alpine` on host port `5433`, avoiding local `5432` conflicts)

## 2. One-Command Fresh-Clone Setup & Run
1. Copy `.env.example` to `.env` (adjust only if port `5433` or `8008` is occupied locally).
2. Create virtual environment and install pinned dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Start PostgreSQL 16 container:
   ```powershell
   docker compose up -d db
   ```
4. Run full reproducible pipeline (generates 200k BYOD records, creates household-disjoint splits, applies schema & indexes, trains on `train`, evaluates `dev`, validates `predictions_dev.csv`, populates `review_queue` & `record_entity_links`):
   ```powershell
   .\.venv\Scripts\python.exe -m src.matching.run_pipeline --mode full --split dev
   ```

## 3. Running Individual Stages
- **Automated Test Suite (single command):**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests -v
  ```
- **Query Plan Benchmark (before / after indexes):**
  ```powershell
  .\.venv\Scripts\python.exe -m src.eval.benchmark_plans --stage before
  .\.venv\Scripts\python.exe -m src.eval.benchmark_plans --stage after --apply-indexes
  ```
- **Start FastAPI Service:**
  ```powershell
  .\.venv\Scripts\uvicorn.exe src.api.app:app --host 0.0.0.0 --port 8008
  ```

## 4. Troubleshooting
- **Port conflict (`5432` or `8000` already allocated):** Defaults use `5433` (Postgres) and `8008` (API). Override `POSTGRES_PORT` / `DATABASE_URL` / `API_PORT` in `.env` if needed.
- **Docker CLI not on PATH on Windows:** Add `C:\Program Files\Docker\Docker\resources\bin` to user `PATH` or invoke the full executable path.
- **Immutability error on `source_records`:** Expected behavior—`trg_source_records_immutable` blocks `UPDATE` and `DELETE`. Reloading via `ingest_splits` uses `ON CONFLICT (record_id) DO NOTHING`.
