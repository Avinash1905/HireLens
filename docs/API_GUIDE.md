# HireLens API Guide

## Running the Server

```bash
python -m hirelens.cli serve --host 127.0.0.1 --port 8000
```

Requires `fastapi` and `uvicorn` to serve HTTP traffic.

## Standard Middleware Headers

Every response (except exempted health routes for rate limiting) includes:

- `X-Request-ID`: Echoed validated caller ID or newly generated UUID4 hex.
- `X-Process-Time-Ms`: Request processing duration in milliseconds.
- `X-RateLimit-Limit` / `X-RateLimit-Remaining`: Token-bucket quota status.
- `Retry-After`: Seconds to wait when HTTP `429` is returned.
- Security headers: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Cache-Control: no-store`.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Service liveness check |
| `GET` | `/ready` | Readiness check including mounted routers |
| `POST` | `/api/v1/candidates` | Create a candidate record |
| `GET` | `/api/v1/candidates` | List candidates filtered by `job_id` or `stage` |
| `PATCH` | `/api/v1/candidates/{id}` | Update stage, skills, experience, or metadata |
| `POST` | `/api/v1/resumes/ingest` | Extract skills and optionally anonymize resume text |
| `POST` | `/api/v1/match` | Rank candidates with BM25 + weighted rubric breakdown |
| `POST` | `/api/v1/interviews` | Schedule a structured interview and generate prompts |
| `POST` | `/api/v1/scorecards` | Submit an evaluator scorecard |
| `GET` | `/api/v1/interviews/calibration/summary` | Aggregate interviewer ratings and recommendations |
| `POST` | `/api/v1/admin/fairness/audit` | Run four-fifths and parity fairness audits |
| `POST` | `/api/v1/admin/jd/lint` | Scan a job description for biased language |
| `GET` | `/api/v1/admin/audit-log` | List hash-chained compliance audit events |
| `GET` | `/api/v1/admin/audit-log/verify` | Verify SHA-256 audit-chain integrity |

## Python SDK Example

```python
from hirelens.api.client import HireLensClient

with HireLensClient("http://127.0.0.1:8000", api_key="your-token") as client:
    print(client.health())
    result = client.lint_jd("Seeking a rockstar engineer", role_title="Backend")
    print(result["inclusivity_score"], result["issues"])
```
