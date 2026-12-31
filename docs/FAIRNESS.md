# Fairness & Bias Auditing Guide

HireLens embeds fairness checks directly into recruiting workflows rather than treating them as an afterthought.

## 1. Blind Resume Review

`ResumeAnonymizer` deterministically redacts SSNs, emails, URLs, phone numbers, street addresses, postal codes, graduation years, explicit candidate names, and gendered pronouns. When `preserve_token_hash=True`, redacted values map to stable hashed placeholders (e.g. `[EMAIL_a1b2c3d4]`) so authorized systems can restore them only after blind screening completes.

## 2. Four-Fifths (80%) Rule

`DisparateImpactAuditor` computes per-group selection rates, compares each eligible cohort against the reference group (highest selection rate by default or explicitly configured), runs a two-proportion z-test for statistical significance, and emits:

- `PASS`: impact ratio >= `ratio_threshold + warn_margin`
- `WARN`: ratio within warning margin above `ratio_threshold`
- `FAIL`: ratio below `ratio_threshold` (default `0.80`)
- `INSUFFICIENT_DATA`: fewer than two groups meet `min_group_size`

## 3. Demographic Parity & Equalized Odds

`ParityMetricsAuditor` tracks:

- **Demographic parity difference**: range gap in selection rates across groups.
- **Equal opportunity difference**: range gap in true positive rates (requires `qualified` labels).
- **False positive rate gap** & **equalized odds difference**: max of TPR and FPR gaps.
- **Predictive parity difference**: range gap in positive predictive value (PPV).

## 4. Job Description Bias Linting

The JD linter scans postings for exclusionary, ageist, gendered, subjective, and ableist terms, returning an inclusivity score (0–100) and concrete neutral rewrites.

## 5. Tamper-Evident Audit Trail

Every fairness audit and JD lint appends a SHA-256 hash-chained entry (`prev_hash` -> `entry_hash`) verifiable through `GET /api/v1/admin/audit-log/verify`.
