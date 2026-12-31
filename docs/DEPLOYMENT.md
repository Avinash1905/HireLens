# Deployment Guide

## Docker Compose (Local Development)

```bash
docker compose -f infra/docker-compose.yml up --build
```

- API: `http://127.0.0.1:8000` (health check at `/health`)
- Frontend UI: `http://127.0.0.1:5173`

## Production Container

`infra/Dockerfile` uses a multi-stage build on `python:3.12-slim`, drops root privileges to the `hirelens` system user, and includes a built-in `/health` probe.

```bash
docker build -f infra/Dockerfile -t hirelens:0.1.0 .
docker run --rm -p 8000:8000 --read-only --tmpfs /tmp hirelens:0.1.0
```

## Kubernetes & Helm

Apply the baseline manifests:

```bash
kubectl apply -f infra/k8s/deployment.yaml
```

Customize scaling, ingress, and environment flags via `infra/helm/values.yaml`. Key environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `HIRELENS_ENV` | `development` | `development`, `test`, `staging`, or `production` |
| `HIRELENS_LOG_JSON` | `true` | Emit structured JSON logs |
| `HIRELENS_LOG_REDACT_PII` | `true` | Redact sensitive fields from logs |
| `HIRELENS_CORS_ORIGINS` | `http://localhost:5173,...` | Comma-separated allowed origins |
| `HIRELENS_RATE_LIMIT_RPM` | `120` | Requests per minute per client key |
| `HIRELENS_RATE_LIMIT_BURST` | `30` | Maximum burst tokens per client key |
