# API Reference — Track E Patient Record Matching

Served by FastAPI ([src/api/app.py](file:///f:/ValueHealthAI/src/api/app.py)), default port `8008`. Interactive OpenAPI documentation is available at `GET /docs` and `GET /openapi.json`.

## Endpoints

### `GET /`
Serves a lightweight interactive HTML Patient Matching UI allowing live queries against `POST /match`, plus quick links to `/docs`, `/health`, and `/version`.

### `GET /health`
Verifies live PostgreSQL connectivity (`SELECT 1`).
- **200 OK:** `{"status": "ok", "db": "connected"}`
- **503 Service Unavailable:** Returned if PostgreSQL cannot be reached.

### `GET /version`
Returns current Git commit SHA, loaded model artifact version, and database schema version.
- **200 OK:** `{"commit_sha": "<sha>", "model_version": "v1.0.0-lgbm-avglink", "schema_version": "001"}`

### `POST /match`
Normalizes an incoming patient record, queries PostgreSQL split-isolated blocking indexes (including bounded `pg_trgm` fuzzy name retrieval), scores candidate pairs with the calibrated LightGBM model, and returns ranked likely matches.
- **Request Body (`MatchRequest`):**
  - `raw_name` *(required, non-empty string)*
  - `source_system` *(default `"clinic"`)*, `split` *(`"train" | "dev" | "sealed_test" | "late_batch"`, default `"dev"`)*
  - Optional: `record_id`, `record_date`, `raw_dob`, `raw_gender`, `raw_phone`, `raw_address`, `raw_member_id`, `extra_attributes`, `top_k` *(1–50, default 10)*
- **Validation:** Blank or placeholder `raw_name` (e.g. `"UNKNOWN"`) returns HTTP `422`.
- **Response (`MatchResponse`):** `query_normalized`, `candidate_count`, `model_version`, and sorted `likely_matches` containing `record_id`, `entity_id`, `source_system`, `full_name_norm`, `dob_norm`, `match_score`, `vetoed`, `review_flagged`, and `reason_code`.

### `GET /review-queue`
Lists candidate pairs routed to human review.
- **Query params:** `split` (default `"dev"`), `status` (`"pending" | "approved_match" | "rejected_match"`), `limit` (1–200, default 25).

### `POST /review-queue/{review_id}/resolve`
Resolves a pending review pair (`{"decision": "approved_match" | "rejected_match", "actor": "..."}`). When approved and the two records belong to different active entities, executes an ACID merge inside the same transaction.

### `POST /entities/merge`
Merges `source_entity_id` into `target_entity_id` inside one ACID transaction using deterministic `ORDER BY entity_id FOR UPDATE` locking and logs every moved record to `entity_link_history`.

### `POST /entities/unmerge`
Splits `record_id` out of a multi-record cluster into a new active entity inside one ACID transaction and records the action in `entity_link_history`.
