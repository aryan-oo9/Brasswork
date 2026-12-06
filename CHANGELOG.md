# Changelog

Implemented capabilities and technical components in Brasswork, organised by functional subsystem.

## Project Foundation and Configuration
- Repository structure, `.gitignore`, `.gitattributes` (preserving LF/bytes under `data/`), `.env.example`, and `requirements.txt`.
- Shared data models and canonical domain constants (`TAGS`, `CHECKS`, `RESULTS`, `ACTIONS`) in `brasswork/models.py`.
- Runtime LLM endpoint validation (`load_llm_settings`), secret masking (`api_key` `repr=False`), OS-environment precedence, and project-root `.env` support (`python-dotenv`, `LLM_TIMEOUT`) in `brasswork/config.py`.

## Data Ingestion and Validation
- Byte-level UTF-8 JSONL reader (`read_jsonl_lines`) and `areas.json` loader (`load_areas`) in `brasswork/ingest.py`.
- Data Dictionary field validation, unique `application_id` enforcement, tolerant optional-field parsing into `Application.issues`, and atomic `rejected.csv` export (`write_rejected` in `brasswork/writers.py`).

## Identity Resolution and Supersession
- Comparison-key normalisation (`normalise_name`, `normalise_email`, `normalise_phone`) using Unicode NFKC, `"Cf"` format-character removal, `casefold()`, whitespace cleanup, and ASCII 10-digit phone extraction (`brasswork/identity.py`).
- Transitive Union-Find identity grouping (`resolve`), aware-datetime ordering with physical line tie-breaking, non-merging possible-duplicate review warnings, and atomic `superseded.csv` output (`write_superseded`).

## Eligibility Rule Engine
- Deterministic workshop eligibility checks (`check_area_open`, `check_age`, `check_induction`, `check_availability`, `check_application`) in `brasswork/rules.py` against `areas.json` `as_of` and `slot_timezone`.
- Timezone-aware weekly slot-overlap solver (`reference_monday`, `to_intervals`, `best_overlap_minutes`) supporting DST transitions, `00:00`/`24:00` cross-midnight intervals, and ±7-day boundary wraps (`brasswork/schedule.py`).
- Atomic per-area deterministic `rule_checks.csv` writer (`write_rule_checks`).

## AI Drafting, Guardrails, and Offline Fallback
- PII-minimised LLM payload builder (`build_payload`), regex and literal PII masking (`_mask_free_text`), repeated-sentence collapsing and head/tail shortening (`MAX_FIELD_CHARS = 4000`), and versioned claim-precision prompt (`PROMPT_VERSION = "1.1"`) in `brasswork/prompts.py`.
- Standard-library `urllib` OpenAI-compatible chat client (`brasswork/llm_client.py`) with `User-Agent: Brasswork/0.1.0`, bounded exponential retries, `Retry-After` respect, HTTP 400 `response_format` fallback, sanitized HTTP error extraction, `QuotaExhaustedError` detection, and credential redaction.
- Draft orchestration (`brasswork/drafter.py`) supporting fenced/prose JSON extraction, single repair retry, offline fallback, 3-failure consecutive endpoint circuit breaker, and atomic response caching (`var/llm_cache/`).
- Strict Pydantic validation (`RawDraft`), tag/area filtering, exact-substring evidence verification, summary decision-language scrubbing (`_DECISION_LANGUAGE_RE`), and deterministic code-side triggers (`signals.py`) enforced via `OR` logic in `finalise_draft` (`brasswork/draft_schema.py`).
- Deterministic keyword-based offline drafter (`draft_offline` in `brasswork/offline.py`) with clause-level negation handling and exact sentence quotes, plus end-to-end CLI pipeline (`brasswork/pipeline.py`, `brasswork/__main__.py`) with `--offline` and `--limit`.

## Evaluation and Metrics
- Pure evaluation metric functions (`tag_scores`, `exact_match`, `review_scores`, `consistency`, `format_metric`) in `brasswork/metrics.py` with `"n/a"` zero-denominator handling excluded from macro averages.
- Evaluation CLI (`python -m brasswork.evaluate` in `brasswork/evaluate.py`) with cache-bypassed uncached timing, fallback exclusion from model scores, atomic per-sample checkpointing (`var/eval_checkpoints/`), `--resume` recovery, and offline baseline report generation (`output/eval_offline.md`).

## Review Workspace, SQLite Decisions, and CSV Export
- Read-only queue, filter, search, analytics, and SHA-256 non-PII fingerprint helpers (`load_review_data`, `filter_review_items`, `get_application_detail`, `compute_review_analytics`, `compute_application_fingerprint`, `compute_draft_fingerprint`, `compare_decision_fingerprints`) in `brasswork/review_data.py`.
- Append-only SQLite store (`init`, `add_decision`, `history`, `latest`, `DecisionRecord`) in `brasswork/store.py` using parameterized `?` queries, per-call `contextlib.closing` connection lifecycle, mandatory `reason` validation for `"decline"`, and `export_csv` with per-application `is_current` calculation and `' ` spreadsheet formula-injection protection (`sanitize_csv_cell`).
- Dark-themed Streamlit master–detail workspace (`app.py`, `.streamlit/config.toml`) with horizontal top navigation (`Review`, `Analytics`, `Decision History`), two-panel Review layout pairing a 33% fixed-height, ID-searchable and filterable application list container with a 67% side-by-side source vs. draft detail pane, evidence traceability, explicit no-default decision form, changed-since-decision warnings, global decision audit view, and `decisions.csv` download.

## Adversarial Testing and Robustness
- Isolated regression test suite (`tests/test_adversarial.py`) verifying threat patterns from prompt injection, SQL injection, XSS/HTML markup, identity-field injection/exfiltration, malformed inputs, compromised model responses, and CSV formula neutralisation end to end across pipeline, SQLite, UI, and export.
