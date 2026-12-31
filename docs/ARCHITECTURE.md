# HireLens Architecture

HireLens is a pure-stdlib-first recruiting intelligence toolkit providing explainable candidate matching, blind-review anonymization, structured interview scorecards, and fairness auditing.

## High-Level Data Flow

```mermaid
flowchart LR
    A[Resume & JD Ingestion] --> B[PII Anonymizer]
    A --> C[Skill & Lexical Indexing]
    C --> D[Hybrid RRF Retriever]
    D --> E[Weighted Rubric Scorer]
    E --> F[Knockout Gate]
    F --> G[Structured Interviews & Scorecards]
    G --> H[Fairness & Parity Auditors]
    H --> I[Hash-Chained Audit Log]
```

## Subsystems

- **`hirelens.core`**: Typed immutable settings (`HireLensSettings`, `load_settings`) and structured error hierarchy (`HireLensError`, `format_error`).
- **`hirelens.matching`**: Okapi BM25 lexical index, cosine vector similarity, weighted Reciprocal Rank Fusion (`HybridRetriever`), configurable rubric scoring (`RubricScorer`), and deterministic must-have knockout gates (`KnockoutChecker`).
- **`hirelens.fairness`**: Reversible-token PII redaction (`ResumeAnonymizer`), EEOC four-fifths disparate-impact auditing (`DisparateImpactAuditor`), demographic parity and equalized odds metrics (`ParityMetricsAuditor`), and registry orchestration (`AuditorRegistry`).
- **`hirelens.api`**: Optional FastAPI app factory (`create_app`), request correlation/rate-limit middleware (`TokenBucketRateLimiter`), Pydantic v2 schemas with dataclass fallbacks, route services, and typed Python SDK (`HireLensClient`).
- **`frontend/`**: React + TypeScript workspace featuring the pipeline board, candidate filter table, match breakdown, interview scorecard view, fairness audit panel, and JD bias linter.

## Optional Dependency Strategy

Core business logic has zero mandatory third-party runtime dependencies. Optional packages (`fastapi`, `pydantic`, `httpx`, `uvicorn`) are guarded with `try/except ImportError`, exposing availability flags and pure-Python fallbacks so unit tests and CLI workflows run reliably in minimal environments.
