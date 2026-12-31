# HireLens

An AI recruiting and talent intelligence platform featuring resume/JD parsing, structured skill extraction, rubric-based candidate matching, interview question generation, scorecard aggregation, fairness & bias auditing, candidate pipeline workflows, FastAPI backend, and React console.

## Module Layout

- `src/hirelens/core/` — config, exceptions, domain models, logging, telemetry, registry, resilience, cache, utils
- `src/hirelens/parsing/` — resume/CV/JD parsers, sectionizer, experience timeline, education & skill taxonomy
- `src/hirelens/matching/` — keyword/BM25, embedding similarity, rubric scorer, knockout checks & ranking
- `src/hirelens/interviews/` — question bank, JD-tailored guides, rubric templates, feedback parser & calibration
- `src/hirelens/fairness/` — PII anonymizer, blind-review mode, disparate-impact audit, drift checks & explainability
- `src/hirelens/pipeline/` — ATS stages, scheduling slots, offer bands, outreach templates, analytics & audit chain
- `src/hirelens/api/` & `cli.py` — FastAPI app, schemas, REST/SSE routes, SDK client & CLI
- `frontend/` — TypeScript/React recruiting console
- `tests/`, `infra/`, `.github/workflows/ci.yml`, `docs/`

## Quick Start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## License

MIT
