# Backend Learning Plan for AI Engineers
**Goal**: Build a production-grade ML serving backend as a portfolio project

**Duration**: 12 weeks · 4hrs/week · Output: 1 complete GitHub repository

---

## Design Principles

- **Already known (Docker, DB)** → fast review, reframed in AI serving context
- **Unknown** → learn by building, every week produces a portfolio artifact
- **Each phase ends with** something writable on a resume

---

## Roadmap Overview

| Phase | Weeks | Topic | Portfolio Output |
|---|---|---|---|
| 1 | 1–2 | API Design & Schema | FastAPI prediction server |
| 2 | 3–4 | Auth & Security | JWT auth middleware |
| 3 | 5–6 | DB & Storage | pgvector RAG + Redis cache |
| 4 | 7–8 | Async Processing | Celery inference pipeline |
| 5 | 9–10 | Container & Deploy | Docker Compose full stack |
| 6 | 11–12 | Monitoring & Wrap-up | Prometheus + Grafana + README |

---

## Phase 1 · API Design & Schema (Weeks 1–2)

**Goal**: Wrap an ML model in a production-ready REST API

### Week 1 — FastAPI basics + Pydantic schema

**Study**
- FastAPI: path/query params, request body
- Pydantic v2: `BaseModel`, `Field`, `model_validator`
- HTTP status codes in practice (200/201/400/422/500)

**Mission**
```
POST /predict  — single inference with Pydantic validation
POST /batch    — multi-sample inference
GET  /health   — model load status
```

**Time**: concept 1h · hands-on 2.5h · review 0.5h

**Output**: Working `/predict` API + Pydantic schema file

**ADR**: FastAPI chosen for type-hint-based auto docs (Swagger) and native Pydantic integration — optimal for managing ML I/O specs

---

### Week 2 — Error handling + SSE streaming

**Study**
- FastAPI custom exception handlers
- Server-Sent Events (SSE) mechanics
- `/health`, `/docs` endpoint design

**Mission**
```
GET  /predict/stream  — SSE streaming response
POST /batch           — multi-consumer batch prediction
GET  /health          — model load state
```

**Time**: concept 1h · hands-on 2.5h · review 0.5h

**Output**: GitHub PR — `feat: streaming prediction endpoint`

**ADR**: SSE over WebSocket for unidirectional server→client streams — lower implementation and operational cost

---

## Phase 2 · Auth & Security (Weeks 3–4)

**Goal**: Add a security layer to the API server

### Week 3 — JWT structure + token issuance

**Study**
- JWT 3-part anatomy (header.payload.signature)
- `python-jose` or `PyJWT`
- Access token vs refresh token

**Mission**
```
POST /auth/token  — issue JWT from username/password
                  — set expiry (exp claim)
                  — SECRET_KEY in .env
```

**Time**: concept 1h · hands-on 2h · review 1h

**Output**: Token issuance endpoint + `.env` secret separation

**ADR**: JWT for stateless auth — no session sharing required when horizontally scaling model servers

---

### Week 4 — Auth middleware + access control

**Study**
- FastAPI `Depends()` for middleware injection
- Bearer token parsing and verification
- 401 vs 403 distinction

**Mission**
```
Depends(verify_token) middleware:
- /predict  → auth required
- /health   → public
- expired token → 401 auto-return
```

**Time**: concept 0.5h · hands-on 3h · review 0.5h

**Output**: GitHub PR — `feat: JWT auth middleware`

**ADR**: `Depends()` pattern chosen to decouple auth logic from endpoints — improves reusability and testability

---

## Phase 3 · DB & Storage (Weeks 5–6)

**Goal**: Implement AI-specific storage patterns

### Week 5 — PostgreSQL prediction log + pgvector

**Study**
- SQLAlchemy 2.0 async basics
- pgvector installation + `vector` column type
- Cosine similarity query with `<->` operator

**Mission**
```sql
-- Store prediction history
-- Save input embeddings
-- Similarity search for past patterns
SELECT * FROM predictions
ORDER BY embedding <-> $1::vector LIMIT 5;
```

**Time**: concept 1h · hands-on 2.5h · review 0.5h

**Output**: pgvector similarity search demo + ERD diagram

**ADR**: pgvector over Pinecone — reuses existing PostgreSQL infra, reduces ops cost, enables full SQL composition

---

### Week 6 — Redis caching + MinIO storage

**Study**
- `redis-py` / `aioredis` basics
- Cache-aside pattern
- MinIO Python SDK for model artifact upload/download

**Mission**
```
same input → Redis cache hit
cache miss → inference → store (TTL 3600s)
model artifacts → stored in MinIO
```

**Time**: concept 1h · hands-on 2.5h · review 0.5h

**Output**: GitHub PR — `feat: redis cache + minio model storage`

**ADR**: Cache impact quantified by measuring response time on repeated identical time-series queries

---

## Phase 4 · Async Processing (Weeks 7–8)

**Goal**: Handle long-running inference asynchronously

### Week 7 — Celery + Redis broker

**Study**
- Celery fundamentals: app, task, worker
- Redis as broker + result backend
- `task.delay()` vs `task.apply_async()`

**Mission**
```
POST /jobs      — register task, return job_id
worker          — runs actual model inference
result          — stored in Redis backend
```

**Time**: concept 1.5h · hands-on 2h · review 0.5h

**Output**: Async inference task + worker run script

**ADR**: Celery over FastAPI `BackgroundTasks` — tasks survive server restarts, workers scale independently

---

### Week 8 — Polling API + retry & DLQ

**Study**
- `AsyncResult` for task status polling
- `autoretry_for` + `max_retries`
- Dead Letter Queue concept and handling strategy

**Mission**
```
GET /jobs/{id}  — PENDING / RUNNING / DONE
failed task     → auto-retry 3 times
final failure   → DLQ log entry
```

**Time**: concept 1h · hands-on 2.5h · review 0.5h

**Output**: GitHub PR — `feat: async inference with retry & DLQ`

**ADR**: Polling vs webhook — polling for client simplicity; webhook when real-time delivery is critical

---

## Phase 5 · Container & Deploy (Weeks 9–10)

**Goal**: Package the entire stack into a single reproducible environment

### Week 9 — Docker Compose multi-container

**Study**
- `depends_on` + `healthcheck`
- Model file: mount vs bake into image
- Inter-service communication via service name on bridge network

**Mission**
```yaml
# docker-compose up brings up:
# api, celery-worker, postgres, redis, minio
```

**Time**: concept 0.5h · hands-on 3h · review 0.5h

**Output**: `docker-compose up` screenshot + README quickstart

**ADR**: Model file mounted (not baked) — swap model versions without image rebuild, faster CI/CD

---

### Week 10 — GitHub Actions CI pipeline

**Study**
- GitHub Actions workflow structure
- `pytest` + coverage automation
- Docker image build + push to GHCR

**Mission**
```yaml
# On every PR:
# 1. ruff lint
# 2. pytest
# 3. Docker image build verification
```

**Time**: concept 1h · hands-on 2.5h · review 0.5h

**Output**: GitHub Actions badge + `.github/workflows/ci.yml`

**ADR**: CI added to demonstrate production readiness and enable automated validation during code review

---

## Phase 6 · Monitoring & Wrap-up (Weeks 11–12)

**Goal**: Operational visibility + finalize portfolio

### Week 11 — Prometheus + Grafana metrics

**Study**
- `prometheus-fastapi-instrumentator`
- Metric types: Counter, Histogram, Gauge
- Grafana dashboard JSON import

**Mission**
```
GET /metrics:
- request count     (Counter)
- inference latency (Histogram)
- Grafana real-time dashboard
```

**Time**: concept 1h · hands-on 2.5h · review 0.5h

**Output**: Grafana dashboard screenshot (for README)

**ADR**: Prometheus pull model minimizes load on model server; integrates with existing Grafana ecosystem

---

### Week 12 — Documentation & portfolio finalization

**Study**
- `structlog` for structured logging with Request ID tracing
- ADR (Architecture Decision Record) format
- System architecture diagram for README

**Mission**
```markdown
README:
- System architecture diagram
- 6 ADR entries
- Relative performance metrics
- Local quickstart guide
```

**Time**: concept 0.5h · hands-on 1.5h · documentation 2h

**Output**: Final README + resume one-liner

---

## Final Portfolio Structure

```
ai-serving-backend/
├── app/
│   ├── main.py          # FastAPI app + endpoints
│   ├── schema.py        # Pydantic I/O schemas
│   ├── predictor.py     # LightGBM + LSTM inference
│   ├── auth.py          # JWT middleware
│   └── tasks.py         # Celery async tasks
├── models/              # Saved model artifacts
├── docker-compose.yml   # Full stack orchestration
├── .github/workflows/   # CI pipeline
├── docs/adr/            # Architecture Decision Records
└── README.md            # Diagram + quickstart + metrics
```

**Resume one-liner**:
> Built a production ML serving system for time-series demand forecasting — FastAPI + Celery async inference, JWT auth, pgvector RAG, Redis caching, Docker Compose orchestration, and Prometheus/Grafana monitoring.

---

## Weekly Time Budget (4hrs/week)

| Activity | Time |
|---|---|
| Concept study (docs + video) | 1h |
| Hands-on coding | 2h |
| Debugging + notes | 1h |

## Weekly Deliverables (non-negotiable)

| # | Deliverable | Purpose |
|---|---|---|
| 1 | Working code committed to GitHub | Proof of implementation |
| 2 | One-line achievement statement | Resume ready |
| 3 | ADR entry (why this tech choice) | Interview preparation |# electricity_demand
