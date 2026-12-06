# Brasswork Technical Design

## 1. System Overview

Brasswork triages makerspace applications through a strict separation between **deterministic code authority** and **advisory drafting**. All validation, repeat-applicant resolution, eligibility evaluation, schema verification, review-trigger enforcement, and human decision persistence run deterministically in Python. Language models (or an offline keyword fallback) run solely to draft concise notes and questions for staff.

```mermaid
flowchart LR
  IN["applications.jsonl + areas.json"] --> ING["ingest.py"] --> REJ["rejected.csv"]
  ING --> ID["identity.py"] --> SUP["superseded.csv"]
  ID --> RUL["schedule.py + rules.py"] --> RC["rule_checks.csv"]
  ID --> DR["prompts.py / offline.py + drafter.py"] --> VAL["draft_schema.py + signals.py"] --> DJ["drafts.jsonl"]
  UI["app.py (review_data.py)"] <-->|read IN/OUT| RC & DJ
  UI <-->|append-only SQLite| ST["store.py (decisions.db)"] --> CSV["decisions.csv"]
```

## 2. Deterministic vs. AI-Assisted Boundary

| Deterministic Code Responsibilities | AI-Assisted Advisory Responsibilities |
|---|---|
| UTF-8 line ingestion & schema rejection (`ingest.py`) | Concise 1–2 sentence neutral `summary` (`prompts.py` / `drafter.py`) |
| Identity normalisation, transitive grouping, supersession (`identity.py`) | Candidate domain `tags` from `TAGS` (8 tags) |
| Area open, age/guardian, induction expiry, TZ slot overlap (`rules.py`, `schedule.py`) | Candidate `suggested_areas` with brief explanations |
| Pydantic schema check, exact-substring `evidence` check, summary neutrality (`draft_schema.py`) | Verbatim quote selection from safe text fields |
| Heuristic review triggers + metadata triggers (`signals.py`) | Follow-up `questions_for_staff` |
| Append-only SQLite storage, SHA-256 change fingerprints, CSV export (`store.py`, `review_data.py`) | Optional `needs_review` escalation (strictly ORed with code triggers) |

Human authority is enforced in both directions: nothing in the pipeline sets or recommends an `ACTIONS` outcome, and the Streamlit form (`app.py`) requires explicit action selection (`index = None`) and staff attribution.

## 3. Data Flow, Ingestion, and Identity Resolution

`read_applications` (`brasswork/ingest.py`) decodes `applications.jsonl` bytes line-by-line so malformed UTF-8 or truncated JSON rejects only that line (logged to `rejected.csv` with 1-based physical line numbers). Required Data Dictionary fields (`application_id`, non-blank `applicant.name`, `email` or `phone`, non-empty `requested_areas`, unique unseen `application_id`) produce `Reject` rows when invalid; malformed optional fields (e.g., non-dict `availability` or `inductions`) degrade cleanly into empty values plus notes recorded in `Application.issues`.

`resolve` (`brasswork/identity.py`) links repeat applicants via NFKC Unicode cleaning (`Cf` format-character removal + casefold), whitespace stripping for emails, and ASCII last-10-digit phone normalisation. Two records merge transitively via Union-Find only if normalised names match, either emails or phones match, and non-blank DOBs do not contradict. Weak overlaps (same name + DOB without shared contact, or shared contact under different names) stay separate and emit `"possible duplicate"` review reasons. Confirmed groups pick the latest timezone-aware `submitted_at` (tie-breaking by later physical line) and emit direct edges to `superseded.csv`. On the provided 210-line dataset: **4 rejected, 206 valid, 1 superseded, 205 current**.

## 4. Deterministic Eligibility Engine

`check_application` (`brasswork/rules.py`) evaluates each distinct requested area in order against `areas.json` (`as_of = 2026-12-01`, `slot_timezone = Asia/Kolkata`):
1. `area_open`: passes only if the area exists and `status == "open"`; otherwise emits one `fail` row and stops further checks for that area.
2. `age`: computes full birthdays reached on `as_of` from `date_of_birth` (ignoring `stated_age`, while flagging mismatches), checking `min_age` and named `guardian` when below `guardian_below`; returns `unclear` if DOB is missing/invalid/future.
3. `induction`: passes when any matching induction code satisfies `completed_on <= as_of` and `as_of < completion + 12 calendar months` (Feb 29 + 12 months maps to Feb 28), enforcing precedence `pass > fail > unclear`.
4. `availability` (`brasswork/schedule.py`): maps applicant weekday windows onto reference week starting the Monday on/after `as_of` using `ZoneInfo` (`tzdata`), handling `00:00`/`24:00`/cross-midnight ranges and ±7-day wrap shifts, passing when any single window overlaps one open slot by **≥ 60 minutes**. Across the 205 current applications, this yields **962 rule rows**.

## 5. Drafting Architecture, PII Minimisation, and Guardrails

`build_payload` (`brasswork/prompts.py`) sends **only** masked/shortened `experience`, `project_idea`, `availability.notes`, `requested_areas`, and public `areas` metadata (`area_id`, `name`, `status`). Structured identity fields (`applicant_name`, `email`, `phone`, `date_of_birth`, `stated_age`, `guardian`, `emergency_contact`, `application_id`, `inductions`) are omitted completely, and `_mask_free_text` redacts literal PII matches plus email/phone patterns (preserving ISO dates) while collapsing repeated sentences and head/tail-truncating fields over 4,000 characters.

`chat` (`brasswork/llm_client.py`) calls `{LLM_BASE_URL}/chat/completions` (`temperature=0`) via stdlib `urllib.request` with `User-Agent: Brasswork/0.1.0`, bounded retries (`MAX_RETRIES=3`) respecting `Retry-After`, HTTP 400 fallback without `response_format`, immediate failure on `401/403/404` or daily quota exhaustion (`QuotaExhaustedError`), and regex credential scrubbing. `draft_applications` (`brasswork/drafter.py`) parses fenced or prose-wrapped JSON, retries once on invalid output, falls back per item to `draft_offline` (`drafted_by="offline"`), trips an early offline circuit breaker after `3` consecutive endpoint failures, and caches successful raw LLM replies under `var/llm_cache/` keyed by endpoint, model, `PROMPT_VERSION` (`"1.1"`), and payload SHA-256.

`finalise_draft` (`brasswork/draft_schema.py`) validates the 10-field Pydantic schema (`RawDraft`), strips unknown tags/areas, parses string booleans strictly (`"false"` → `False`), drops empty or non-verbatim evidence quotes, replaces any `summary` containing decision language (`_DECISION_LANGUAGE_RE`) with a neutral notice, and computes `needs_review = model_flag OR code_repairs OR signal_reasons` (`brasswork/signals.py`).

## 6. Evaluation, Human Review Workspace, and Decision Persistence

`brasswork/metrics.py` and `brasswork/evaluate.py` evaluate drafting uncached against `data/labelled_sample.jsonl` (`30` samples), measuring per-tag/micro/macro P/R/F1 (`n/a` excluded from macro averages), exact match, `needs_review` accuracy/precision/recall, cross-run consistency, and uncached fresh-call latency while excluding offline fallbacks from model metrics and saving per-sample checkpoints (`--resume`). Offline baseline metrics (`output/eval_offline.md`) stand at Micro F1 `0.952`, Exact Match `0.867`, `needs_review` F1 `1.000`; multi-run live LLM evaluation (`output/eval.md`) remains pending endpoint daily token quota.

The Streamlit interface (`app.py`, `.streamlit/config.toml`) renders a dark master–detail workspace with horizontal top navigation (**Review**, **Analytics**, **Decision History**) over `review_data.py` with zero `st.markdown` or `unsafe_allow_html` rendering of untrusted text. **Review** pairs a bounded fixed-height, ID-searchable and filterable application list panel alongside a full detail view, change-detection banners comparing non-PII SHA-256 `app_fingerprint` and `draft_fingerprint` values against the latest saved decision, and an explicit decision form. `brasswork/store.py` opens per-operation SQLite connections (`var/decisions.db`) using `?` placeholders, storing append-only rows (`book_induction`, `ask_for_information`, `decline` with mandatory reason) isolated from `output/` pipeline reruns, and exports full history (`decisions.csv`) with per-application `is_current` and `'`-prefixed formula-injection neutralisation (`sanitize_csv_cell`).

## 7. Key Trade-offs and Known Limitations

- **Heuristics over black-box gates:** Keyword/regex review signals (`signals.py`) and English-centred offline tags (`offline.py`) miss paraphrases, non-English sensitive terms outside stopword/non-Latin rules, and zero-width character obfuscation; staff must read every application.
- **Minimal prompt omission trade-off:** Excluding structured `availability.windows` protects payload minimisation but occasionally causes LLM notes claiming missing availability despite `availability=pass` in deterministic rules.
- **Residual decision wording scope:** Summary decision words are scrubbed deterministically, while `suggested_areas[].reason` and `questions_for_staff` rely on prompt constraints plus visible `"AI DRAFT — NOT A DECISION"` UI banners.
- **Local single-node SQLite scope:** `var/decisions.db` provides durable append-only auditability without multi-user authentication or distributed concurrency locking, and area `capacity` values in `areas.json` are informational only.
