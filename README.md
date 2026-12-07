# Brasswork

**Brasswork** is an application-triage pipeline and human review workspace built for **Brasswork Makerspace** around a strict operational boundary: **AI drafts notes; people make admission decisions.**

**Demo Walkthrough:** [Watch the 3-minute demo video](https://drive.google.com/file/d/1cWnof9C0M3ZQg7Yx8R2p11ObeB8Uxl5j/view?usp=sharing)

## Overview

Makerspace staff receive semi-structured workshop applications containing malformed lines, repeat submissions, time-zone availability windows, area prerequisites, and untrusted free text. Brasswork separates deterministic eligibility logic from advisory drafting:

- **Code** validates records, resolves repeat applicants, evaluates deterministic workshop rules (`area_open`, `age`, `induction`, `availability`), checks draft integrity, and enforces human-review triggers.
- **Drafting** summarizes free text using an OpenAI-compatible LLM (or deterministic offline keyword rules) strictly inside a validated 10-field advisory schema.
- **Staff** inspect applications alongside rule checks, verbatim evidence quotes, and advisory notes in a Streamlit review workspace and explicitly record decisions into an append-only SQLite store.

No pipeline module, prompt, or draft validator ever approves, rejects, or preselects an admission outcome.

## Key Features

- **Fault-tolerant JSONL ingestion (`ingest.py`):** Per-line UTF-8 decoding and schema validation logging invalid lines and duplicate IDs to `rejected.csv` without stopping on bad input.
- **Identity normalisation and supersession (`identity.py`):** NFKC/format-character cleaning, 10-digit phone matching, transitive Union-Find grouping, aware-datetime ordering into `superseded.csv`, and non-merging possible-duplicate warnings.
- **Deterministic eligibility rules (`schedule.py`, `rules.py`):** Area status checks, DOB-based age/guardian rules (`as_of = 2026-12-01`), 12-calendar-month induction expiry, and `ZoneInfo` slot-overlap calculation (`>= 60` minutes).
- **AI-assisted drafting and schema guardrails (`prompts.py`, `llm_client.py`, `drafter.py`, `draft_schema.py`):** PII-minimised payloads, bounded HTTP retries, response caching under `var/llm_cache/`, exact-substring evidence verification, decision-word scrubbing, and automatic fallback to offline drafting.
- **Offline independence (`offline.py`):** Deterministic keyword tagging with negation handling and sentence-level evidence requiring zero network calls or API keys.
- **Code-side review signals (`signals.py`):** Enforces `needs_review = True` via `OR` logic for empty/placeholder text, non-English text, health/fee/legal disclosures, prompt injection, HTML/script markup, long fields, age contradictions, and possible duplicates.
- **Evaluation suite (`metrics.py`, `evaluate.py`):** Micro/macro/per-tag precision, recall, F1, exact match, `needs_review` metrics, latency tracking, incremental checkpointing, and `--resume` support.
- **Streamlit master–detail review workspace (`app.py`, `review_data.py`, `store.py`):** Horizontal navigation (**Review**, **Analytics**, **Decision History**), ID search and multi-facet filtering, side-by-side source vs. draft inspection, explicit no-default decision form, SHA-256 change-detection warnings, append-only SQLite storage (`var/decisions.db`), and formula-safe `decisions.csv` export.

## Architecture Overview

```mermaid
flowchart LR
  IN["data/ (Read-only)<br/>applications.jsonl, areas.json"] --> PIPE["CLI Pipeline<br/>python -m brasswork"]
  PIPE -->|normal| LLM["OpenAI-compatible API<br/>(prompts + llm_client + cache)"]
  PIPE -->|--offline| OFF["Offline Keyword Drafter<br/>(no network / no key)"]
  PIPE --> OUT["output/<br/>rejected.csv, superseded.csv,<br/>rule_checks.csv, drafts.jsonl"]
  IN --> UI["Streamlit Workspace<br/>streamlit run app.py"]
  OUT --> UI
  UI <--> DB[("var/decisions.db<br/>Append-only human decisions")]
  DB --> CSV["decisions.csv Export"]
```

### Repository Structure

```text
Brasswork/
  app.py                    Streamlit master-detail review workspace
  .streamlit/config.toml    Dark theme tokens and telemetry opt-out (gatherUsageStats = false)
  brasswork/
    __main__.py             Pipeline CLI entry point (`python -m brasswork`)
    config.py               Environment and project-root `.env` loader (`LLM_*`)
    models.py               Canonical constants (`TAGS`, `CHECKS`, `RESULTS`, `ACTIONS`) & dataclasses
    ingest.py               UTF-8 line reader, schema checks, `areas.json` loader
    identity.py             Name/email/phone normalisation and transitive supersession
    schedule.py             `ZoneInfo` interval conversion and slot-overlap solver
    rules.py                Deterministic `area_open`, `age`, `induction`, `availability` rules
    signals.py              Deterministic content and metadata review triggers
    draft_schema.py         Pydantic draft validator, substring evidence check, neutrality repairs
    offline.py              Deterministic offline keyword drafter
    prompts.py              PII-free payload builder, contact masking, versioned system prompt
    llm_client.py           Stdlib `urllib` chat client, retries, quota detection, secret scrubbing
    drafter.py              LLM/offline orchestration, JSON extraction, circuit breaker, disk cache
    writers.py              Atomic CSV and JSONL writers
    pipeline.py             End-to-end triage runner
    metrics.py              Tag and review-flag evaluation metrics
    evaluate.py             Evaluation runner with incremental checkpoints and Markdown reporting
    review_data.py          UI data loader, filters, analytics, and SHA-256 fingerprints
    store.py                Append-only SQLite store (`decisions.db`) and safe CSV exporter
  tests/                    Automated unit, integration, adversarial, and `AppTest` suites
    fixtures/               Isolated malformed-line fixtures
  data/                     Unmodified copies of input data (`applications.jsonl`, `areas.json`, `labelled_sample.jsonl`)
  output/                   Generated deliverables and `eval_offline.md`
  var/                      Gitignored runtime directory (`llm_cache/`, `eval_checkpoints/`, `decisions.db`)
  requirements.txt          Runtime and test dependencies (`pydantic`, `python-dotenv`, `streamlit`, `tzdata`, `pytest`)
  .env.example              Template of supported LLM environment variable names (no values)
  .gitignore                Excludes `.env`, virtualenvs, caches, and SQLite databases
  .gitattributes            Preserves byte-exact line endings for `data/`
  DESIGN.md                 Concise technical design document
  AI_LOG.md                 Record of AI assistance, human oversight, and limitations
  CHANGELOG.md              Implemented capability summary
```

## Installation and Setup

**Requirements:** Python **3.11+** (`zoneinfo` with `tzdata` for Windows timezone resolution).

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### macOS / Linux (bash)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Environment Configuration (LLM Mode Only)

Running in `--offline` mode or running the Streamlit review app on existing outputs requires no API credentials. For LLM drafting or LLM evaluation, set variables in the OS environment or copy `.env.example` to `.env` inside `Brasswork/` (`.env` is gitignored; explicit OS environment variables always override `.env`):

```text
LLM_BASE_URL=https://api.example.com/v1
LLM_MODEL=model-name
LLM_API_KEY=your-key-or-local-placeholder
```

Optional: `LLM_TIMEOUT` (positive seconds, defaults to `60.0`). Never commit `.env` or print credentials in logs.

## Execution Instructions

### 1. Offline Pipeline (Zero Network / Zero Credentials)

```powershell
python -m brasswork --input data --output output --offline
```

- `--input <dir>`: Folder containing `applications.jsonl` and `areas.json`.
- `--output <dir>`: Destination folder (created automatically; refused if equal to `--input`).
- `--offline`: Uses deterministic keyword drafting (`drafted_by = "offline"`, `model = ""`).

### 2. LLM Pipeline & Limited Trial Runs

```powershell
# Process all current applications using configured LLM endpoint
python -m brasswork --input data --output output

# Process only the first N current applications (for smoke testing)
python -m brasswork --input data --output output --limit 5
```

- Responses are cached atomically under `var/llm_cache/` by endpoint URL, model, `PROMPT_VERSION`, and payload hash.
- Individual invalid replies retry once; endpoint/reply failures fall back individually to the offline drafter (`endpoint_failure` / `invalid_response` counters reported at completion, tripping offline mode for remaining items after `3` consecutive endpoint failures).

### 3. Evaluation Runner (`python -m brasswork.evaluate`)

```powershell
# Offline evaluation against data/labelled_sample.jsonl (30 samples, 1 pass)
python -m brasswork.evaluate --input data --output output --offline --eval-name eval_offline.md

# Multi-run LLM evaluation (3 uncached passes; checkpoints under var/eval_checkpoints/)
python -m brasswork.evaluate --input data --output output --runs 3

# Resume an interrupted or quota-halted LLM evaluation from its checkpoint
python -m brasswork.evaluate --input data --output output --runs 3 --resume
```

Arguments: `--input`, `--output`, `--offline`, `--runs <N>`, `--eval-name <filename>`, `--resume`, and `--checkpoint <path>`.

### 4. Review Application (`streamlit run app.py`)

```powershell
# Default folders (--input data --output output --db var/decisions.db)
streamlit run app.py

# Explicit custom folders and SQLite path
streamlit run app.py -- --input data --output output --db var/decisions.db
```

Usage statistics collection is disabled in `.streamlit/config.toml` (`gatherUsageStats = false`).

## Review Application Usage

The horizontal top navigation bar switches between three views while preserving active Review filters and selection state:

1. **Review (Default Master–Detail Workspace):**
   - **Left panel:** Application count, ID search box (`Search by application ID`), filters (`Needs review status`, `Area filter scope`, `Areas`, `Tags`, `Rule-check outcome`, `Reset filters`), clear selection state, and a fixed-height scrollable application list container showing ID, `NEEDS REVIEW` / `OK`, requested areas, and compact rule summary (`[PASS]` / `[FAIL]` / `[UNCLEAR]`). Selecting a card updates the right panel immediately.
   - **Right panel:** Displays an explicit **`AI DRAFT — NOT A DECISION`** (or `OFFLINE DRAFT`) banner, non-PII overview, superseded history, requested vs. suggested areas, tags/review reasons, deterministic rule checks table, side-by-side original verbatim text vs. generated draft, availability/induction context, verbatim evidence traceability quotes, change-detection warnings (`changed since last decision`), and the **Record Staff Decision** form.
   - **Explicit human decision boundary:** No action is preselected (`index = None`); only `book_induction`, `ask_for_information`, or `decline` (requiring a non-empty `reason`) are accepted, and a non-empty `staff_name` is required. Submitting appends one row to SQLite and refreshes latest-decision and chronological history immediately.
2. **Analytics:** Read-only aggregate counts (`Current Applications`, `Needs Review`, `Not Flagged`, `Apps With Rule Fail`), requested-area and rule-outcome bar charts, draft-source counts, and the PII-free overview table.
3. **Decision History:** Global append-only audit log across all applications showing `Current` vs. `Historical` status and the **Export `decisions.csv`** download button (`id`–`draft_fingerprint` plus `is_current`). Empty databases download cleanly as a header-only CSV without writing SQLite files.

## Generated Outputs and Runtime State

- **`output/rejected.csv`** (`line_number,application_id,reason`): Unparsable lines, missing required fields, and duplicate IDs.
- **`output/superseded.csv`** (`application_id,replaced_by`): Older submissions from confirmed repeat applicants mapped directly to the latest submission.
- **`output/rule_checks.csv`** (`application_id,area_id,check,result,detail`): Deterministic eligibility outcomes (`pass`, `fail`, `unclear`) per requested area (`area_open` failure stops further checks for that closed/unknown area).
- **`output/drafts.jsonl`**: One 10-field JSON draft per current application (`application_id`, `tags`, `summary`, `suggested_areas`, `evidence`, `questions_for_staff`, `needs_review`, `review_reasons`, `drafted_by`, `model`). The current generated output contains 205 LLM drafts (`openai/gpt-oss-20b`, 0 fallbacks).
- **`output/eval_offline.md`**: Complete offline evaluation report generated deterministically from `data/labelled_sample.jsonl`.
- **`var/decisions.db`**: Separate append-only SQLite decision store kept outside `output/` so pipeline reruns never overwrite staff decisions.

## Testing and Verification

Run the full automated suite from `Brasswork/`:

```powershell
.\.venv\Scripts\pytest.exe -v
```

- **Automated coverage (`296 passed`):** Covers ingestion edge cases, identity normalisation/supersession, timezone/DST/overnight availability rules, 12-calendar-month induction boundaries, Pydantic schema repair, payload PII stripping, mocked LLM retries/403 diagnostics/quota stops, metrics math, checkpoint resume, append-only SQLite concurrency, formula-safe CSV round-trips, adversarial inputs (`tests/test_adversarial.py`), and headless Streamlit `AppTest` navigation, form validation, fingerprinting, and export behaviour.
- **Offline evaluation metrics (`output/eval_offline.md`):** On the 30-sample `labelled_sample.jsonl`, offline drafting achieved Micro P/R/F1 `0.952`, Macro F1 `0.957` (7 defined tags; `laser_cutting` has 0 ground-truth positives -> `n/a`), exact tag match `0.867`, and `needs_review` accuracy `1.000` / precision `1.000` / recall `1.000`. Note that many `applications.jsonl` sentences overlap `labelled_sample.jsonl`, so offline keyword scores overestimate performance on unseen wording.
- **Verification scope boundaries:** Interactive live Chrome DevTools inspection could not run automatically because Chrome remote debugging was not active in the test environment (verified instead via `AppTest` over real data and headless server launch). Multi-run live LLM evaluation (`output/eval.md`) remains pending due to endpoint daily token quota limits.

## Limitations and Assumptions

- **Advisory drafts require full human reading:** Both LLM and offline drafts can miss nuances or extrapolate (for example, `APP-89616` suggested Woodshop follow-ups referencing laser engraving, and omitted structured availability windows can prompt model notes about empty availability text).
- **Heuristic review triggers are bypassable:** Regex rules in `signals.py` catch common English disclosures and literal injection phrases, not adversarial paraphrases, non-English medical/legal disclosures, or zero-width obfuscation (`U+200B`).
- **Decision-language neutrality applies to `summary` only:** `_clean_summary` scrubs approval/rejection wording in `summary`, whereas `suggested_areas[].reason` and `questions_for_staff` are not rewritten (mitigated by UI non-decision banners and explicit staff form controls).
- **Offline keyword classifier scope:** English-focused keyword lists in `offline.py` are brittle outside seen vocabulary.
- **Identity & capacity scope:** Re-applications that change both email and phone are flagged only if weak criteria match rather than merged automatically; area `capacity` values in `areas.json` are informational only; single-node SQLite assumes local review usage without multi-user authentication or row locking.
