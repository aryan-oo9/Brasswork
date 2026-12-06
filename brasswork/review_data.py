"""Pure loading, validation, joining, filtering, and detail retrieval for U7.1–U7.2 review UI."""

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

from brasswork.identity import resolve
from brasswork.ingest import IngestError, load_areas, read_applications
from brasswork.models import Application, Area, RESULTS, TAGS
from brasswork.store import DEFAULT_DB_PATH, DecisionRecord
from brasswork.writers import REJECTED_HEADER, RULE_CHECKS_HEADER, SUPERSEDED_HEADER

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR: Path = Path("data")
DEFAULT_OUTPUT_DIR: Path = Path("output")

_ALLOWED_RESULTS: frozenset[str] = frozenset(RESULTS)


class ReviewDataError(ValueError):
    """Raised when required pipeline outputs or inputs are missing or malformed."""


@dataclass(frozen=True)
class EvidenceDetail:
    """One draft evidence quote paired with the exact original source field text."""

    field: str
    quote: str
    source_text: str
    exact_match: bool


@dataclass(frozen=True)
class RuleCheckRow:
    """One persisted deterministic rule-check row from output/rule_checks.csv."""

    area_id: str
    check: str
    result: str
    detail: str


@dataclass(frozen=True)
class ReviewListItem:
    """PII-minimized current application row combining draft and rule-check summaries."""

    application_id: str
    requested_areas: tuple[str, ...]
    suggested_areas: tuple[str, ...]
    tags: tuple[str, ...]
    needs_review: bool
    rule_outcomes: tuple[str, ...]
    rule_check_counts: Mapping[str, int]
    rule_summary: str
    drafted_by: str
    model: str
    source_label: str


@dataclass(frozen=True)
class ApplicationDetail:
    """Complete read-only detail payload joining source app, draft, evidence, and rules."""

    application_id: str
    applicant_name: str
    submitted_at: str
    channel: str
    requested_areas: tuple[str, ...]
    area_labels: Mapping[str, str]
    suggested_areas: tuple[dict[str, str], ...]
    tags: tuple[str, ...]
    summary: str
    evidence: tuple[EvidenceDetail, ...]
    questions_for_staff: tuple[str, ...]
    needs_review: bool
    review_reasons: tuple[str, ...]
    drafted_by: str
    model: str
    source_label: str
    experience: str
    project_idea: str
    availability_timezone: str | None
    availability_windows: tuple[dict[str, str], ...]
    availability_notes: str
    inductions: tuple[dict[str, str], ...]
    has_guardian: bool
    rule_checks: tuple[RuleCheckRow, ...]
    replaces_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReviewDataset:
    """Loaded review queue with warnings, non-active counts, and application details."""

    items: tuple[ReviewListItem, ...]
    rejected_count: int
    superseded_count: int
    available_areas: tuple[str, ...]
    available_tags: tuple[str, ...]
    warnings: tuple[str, ...]
    details_by_id: Mapping[str, ApplicationDetail] = field(default_factory=dict)


@dataclass(frozen=True)
class ReviewFilters:
    """Combined immutable filter criteria for the application list view."""

    needs_review: str = "all"  # "all" | "needs_review" | "clear"
    areas: tuple[str, ...] = ()
    area_scope: str = "any"  # "any" | "requested" | "suggested"
    tags: tuple[str, ...] = ()
    rule_outcomes: tuple[str, ...] = ()
    search_query: str = ""


@dataclass(frozen=True)
class ReviewAnalytics:
    """Aggregate, PII-free summary statistics derived from loaded dataset records."""

    total_current: int
    rejected_count: int
    superseded_count: int
    needs_review_count: int
    not_flagged_count: int
    rule_row_counts: Mapping[str, int]
    apps_with_rule_fail: int
    apps_with_rule_unclear: int
    requested_area_counts: tuple[tuple[str, int], ...]
    suggested_area_counts: tuple[tuple[str, int], ...]
    draft_source_counts: tuple[tuple[str, int], ...]


def default_filters() -> ReviewFilters:
    """Return the default unfiltered ReviewFilters."""
    return ReviewFilters()


def get_application_detail(
    dataset: ReviewDataset,
    application_id: str | None,
) -> ApplicationDetail | None:
    """Safely look up one ApplicationDetail by stable application_id (None if missing/stale)."""
    if not isinstance(application_id, str) or not application_id.strip():
        return None
    return dataset.details_by_id.get(application_id.strip())


def parse_app_args(argv: Sequence[str] | None = None) -> tuple[Path, Path]:
    """Parse optional `--input` and `--output` paths passed after `--` to Streamlit."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--input", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_DIR))
    args, _unknown = parser.parse_known_args(argv)

    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.is_absolute() and not input_path.exists():
        candidate = PROJECT_ROOT / input_path
        if candidate.exists():
            input_path = candidate
    if not output_path.is_absolute() and not output_path.exists():
        candidate = PROJECT_ROOT / output_path
        if candidate.exists():
            output_path = candidate
    return input_path, output_path


def parse_db_arg(argv: Sequence[str] | None = None) -> Path:
    """Parse optional `--db` path passed after `--` to Streamlit, defaulting to `var/decisions.db`."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--db", default=None)
    args, _unknown = parser.parse_known_args(argv)
    if args.db is None or not str(args.db).strip():
        return DEFAULT_DB_PATH
    return Path(str(args.db).strip())


def _read_csv_checked(
    path: Path,
    expected_header: tuple[str, ...],
) -> list[list[str]]:
    """Read a UTF-8 CSV file and verify its exact header row."""
    if not path.is_file():
        raise ReviewDataError(
            f"Missing output file '{path.name}' in {path.parent}. "
            "Run the pipeline first (for example: python -m brasswork --input data --output output --offline)."
        )
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ReviewDataError(f"Could not read '{path.name}': {exc}") from exc

    if not rows:
        raise ReviewDataError(f"Malformed CSV '{path.name}': file is empty (missing header).")
    if tuple(rows[0]) != expected_header:
        raise ReviewDataError(
            f"Malformed CSV '{path.name}': expected header {list(expected_header)}, "
            f"got {rows[0]!r}."
        )
    return rows[1:]


def _load_rejected_ids(path: Path) -> tuple[set[str], int]:
    """Read rejected.csv, validate row widths, and return non-empty IDs + total rows."""
    rows = _read_csv_checked(path, REJECTED_HEADER)
    rejected_ids: set[str] = set()
    for row_idx, row in enumerate(rows, start=2):
        if len(row) != len(REJECTED_HEADER):
            raise ReviewDataError(
                f"Malformed row {row_idx} in '{path.name}': expected 3 columns, got {len(row)}."
            )
        app_id = row[1].strip()
        if app_id:
            rejected_ids.add(app_id)
    return rejected_ids, len(rows)


def _load_superseded_data(path: Path) -> tuple[set[str], dict[str, tuple[str, ...]], int]:
    """Read superseded.csv, returning superseded IDs, inverse replacement history, and row count."""
    rows = _read_csv_checked(path, SUPERSEDED_HEADER)
    superseded_ids: set[str] = set()
    replaces_map: dict[str, list[str]] = defaultdict(list)

    for row_idx, row in enumerate(rows, start=2):
        if len(row) != len(SUPERSEDED_HEADER):
            raise ReviewDataError(
                f"Malformed row {row_idx} in '{path.name}': expected 2 columns, got {len(row)}."
            )
        app_id = row[0].strip()
        replaced_by = row[1].strip()
        if not app_id or not replaced_by:
            raise ReviewDataError(
                f"Malformed row {row_idx} in '{path.name}': application_id and replaced_by must be non-empty."
            )
        superseded_ids.add(app_id)
        if app_id not in replaces_map[replaced_by]:
            replaces_map[replaced_by].append(app_id)

    frozen_replaces = {k: tuple(v) for k, v in replaces_map.items()}
    return superseded_ids, frozen_replaces, len(rows)


def _load_rule_checks_by_app(
    path: Path,
) -> tuple[dict[str, list[RuleCheckRow]], dict[str, list[str]]]:
    """Read rule_checks.csv and group RuleCheckRow entries + ordered area IDs by app ID."""
    rows = _read_csv_checked(path, RULE_CHECKS_HEADER)
    checks_by_app: dict[str, list[RuleCheckRow]] = defaultdict(list)
    areas_by_app: dict[str, list[str]] = defaultdict(list)

    for row_idx, row in enumerate(rows, start=2):
        if len(row) != len(RULE_CHECKS_HEADER):
            raise ReviewDataError(
                f"Malformed row {row_idx} in '{path.name}': expected 5 columns, got {len(row)}."
            )
        app_id, area_id, check_name, result, detail = (cell.strip() for cell in row)
        if not app_id or not area_id or not check_name:
            raise ReviewDataError(
                f"Malformed row {row_idx} in '{path.name}': empty application_id, area_id, or check."
            )
        if result not in _ALLOWED_RESULTS:
            raise ReviewDataError(
                f"Malformed row {row_idx} in '{path.name}': invalid rule result {result!r}."
            )
        checks_by_app[app_id].append(
            RuleCheckRow(
                area_id=area_id,
                check=check_name,
                result=result,
                detail=detail,
            )
        )
        if area_id not in areas_by_app[app_id]:
            areas_by_app[app_id].append(area_id)

    return checks_by_app, areas_by_app


def _validate_str_list(value: Any, *, field: str, line_number: int) -> tuple[str, ...]:
    """Validate an optional JSON string list safely without coercing scalars."""
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ReviewDataError(
            f"Malformed drafts.jsonl line {line_number}: '{field}' must be a list of strings."
        )
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in value:
        trimmed = item.strip()
        if trimmed and trimmed not in seen:
            seen.add(trimmed)
            cleaned.append(trimmed)
    return tuple(cleaned)


def _extract_suggested_areas(
    value: Any,
    *,
    line_number: int,
) -> tuple[tuple[str, ...], tuple[dict[str, str], ...]]:
    """Extract unique suggested area IDs plus `{area_id, reason}` dicts safely."""
    if value is None:
        return (), ()
    if not isinstance(value, list):
        raise ReviewDataError(
            f"Malformed drafts.jsonl line {line_number}: 'suggested_areas' must be a list."
        )
    seen: set[str] = set()
    ids: list[str] = []
    items: list[dict[str, str]] = []
    for entry in value:
        if not isinstance(entry, Mapping):
            raise ReviewDataError(
                f"Malformed drafts.jsonl line {line_number}: suggested_areas entry must be an object."
            )
        area_id = entry.get("area_id")
        if not isinstance(area_id, str):
            raise ReviewDataError(
                f"Malformed drafts.jsonl line {line_number}: suggested_areas.area_id must be a string."
            )
        reason = entry.get("reason", "")
        if reason is None:
            reason = ""
        if not isinstance(reason, str):
            raise ReviewDataError(
                f"Malformed drafts.jsonl line {line_number}: suggested_areas.reason must be a string."
            )
        trimmed = area_id.strip()
        if trimmed and trimmed not in seen:
            seen.add(trimmed)
            ids.append(trimmed)
            items.append({"area_id": trimmed, "reason": reason.strip()})
    return tuple(ids), tuple(items)


def _extract_evidence_items(
    value: Any,
    *,
    line_number: int,
) -> tuple[dict[str, str], ...]:
    """Validate draft evidence list entries safely without mutating quote strings."""
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ReviewDataError(
            f"Malformed drafts.jsonl line {line_number}: 'evidence' must be a list."
        )
    cleaned: list[dict[str, str]] = []
    for entry in value:
        if not isinstance(entry, Mapping):
            raise ReviewDataError(
                f"Malformed drafts.jsonl line {line_number}: evidence entry must be an object."
            )
        field_name = entry.get("field")
        quote = entry.get("quote")
        if not isinstance(field_name, str) or not isinstance(quote, str):
            raise ReviewDataError(
                f"Malformed drafts.jsonl line {line_number}: evidence field and quote must be strings."
            )
        cleaned.append({"field": field_name.strip(), "quote": quote})
    return tuple(cleaned)


def _load_drafts_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read and validate generated draft objects from drafts.jsonl."""
    if not path.is_file():
        raise ReviewDataError(
            f"Missing output file '{path.name}' in {path.parent}. "
            "Run the pipeline first (for example: python -m brasswork --input data --output output --offline)."
        )

    drafts: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    raw_bytes = path.read_bytes()

    for line_no, raw_line in enumerate(raw_bytes.splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            text = raw_line.decode("utf-8")
            obj = json.loads(text)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ReviewDataError(
                f"Malformed drafts.jsonl line {line_no}: {exc}"
            ) from exc

        if not isinstance(obj, dict):
            raise ReviewDataError(
                f"Malformed drafts.jsonl line {line_no}: expected JSON object."
            )

        app_id = obj.get("application_id")
        if not isinstance(app_id, str) or not app_id.strip():
            raise ReviewDataError(
                f"Malformed drafts.jsonl line {line_no}: missing valid 'application_id'."
            )
        clean_id = app_id.strip()
        if clean_id in seen_ids:
            raise ReviewDataError(
                f"Malformed drafts.jsonl line {line_no}: duplicate application_id '{clean_id}'."
            )
        seen_ids.add(clean_id)

        tags = _validate_str_list(obj.get("tags"), field="tags", line_number=line_no)
        suggested_ids, suggested_items = _extract_suggested_areas(
            obj.get("suggested_areas"), line_number=line_no
        )
        evidence = _extract_evidence_items(obj.get("evidence"), line_number=line_no)
        questions = _validate_str_list(
            obj.get("questions_for_staff"),
            field="questions_for_staff",
            line_number=line_no,
        )
        review_reasons = _validate_str_list(
            obj.get("review_reasons"),
            field="review_reasons",
            line_number=line_no,
        )

        raw_summary = obj.get("summary", "")
        if raw_summary is None:
            raw_summary = ""
        if not isinstance(raw_summary, str):
            raise ReviewDataError(
                f"Malformed drafts.jsonl line {line_no}: 'summary' must be a string."
            )

        raw_review = obj.get("needs_review", False)
        if not isinstance(raw_review, bool):
            raise ReviewDataError(
                f"Malformed drafts.jsonl line {line_no}: 'needs_review' must be a strict bool."
            )

        drafted_by = obj.get("drafted_by", "")
        model = obj.get("model", "")
        if drafted_by is None:
            drafted_by = ""
        if model is None:
            model = ""
        if not isinstance(drafted_by, str) or not isinstance(model, str):
            raise ReviewDataError(
                f"Malformed drafts.jsonl line {line_no}: 'drafted_by' and 'model' must be strings."
            )

        drafts.append(
            {
                "application_id": clean_id,
                "tags": tags,
                "summary": raw_summary,
                "suggested_area_ids": suggested_ids,
                "suggested_areas": suggested_items,
                "evidence": evidence,
                "questions_for_staff": questions,
                "needs_review": raw_review,
                "review_reasons": review_reasons,
                "drafted_by": drafted_by.strip(),
                "model": model.strip(),
            }
        )

    return drafts


def _summarise_rule_checks(
    checks: Sequence[RuleCheckRow],
) -> tuple[tuple[str, ...], dict[str, int], str]:
    """Compute ordered outcome set, counts, and concise summary string for an app."""
    counts = {"pass": 0, "fail": 0, "unclear": 0}
    for row in checks:
        counts[row.result] += 1

    ordered_outcomes = tuple(
        outcome for outcome in RESULTS if counts[outcome] > 0
    )
    if not checks:
        return (), counts, "No rule checks"

    parts = [f"{counts[o]} {o}" for o in RESULTS if counts[o] > 0]
    return ordered_outcomes, counts, ", ".join(parts)


def _pair_evidence_with_source(
    raw_evidence: Sequence[Mapping[str, str]],
    app_obj: Application | None,
) -> tuple[EvidenceDetail, ...]:
    """Link each evidence quote to its exact unmodified source field text."""
    source_map: dict[str, str] = {}
    if app_obj is not None:
        source_map = {
            "experience": app_obj.experience,
            "project_idea": app_obj.project_idea,
            "availability.notes": app_obj.availability_notes,
        }

    paired: list[EvidenceDetail] = []
    for entry in raw_evidence:
        field_name = entry["field"]
        quote = entry["quote"]
        source_text = source_map.get(field_name, "")
        is_exact = bool(quote) and field_name in source_map and quote in source_text
        paired.append(
            EvidenceDetail(
                field=field_name,
                quote=quote,
                source_text=source_text,
                exact_match=is_exact,
            )
        )
    return tuple(paired)


def load_review_data(
    input_dir: str | Path,
    output_dir: str | Path,
) -> ReviewDataset:
    """Load pipeline outputs and input context into a validated ReviewDataset."""
    out_path = Path(output_dir)
    if not out_path.is_dir():
        raise ReviewDataError(
            f"Output directory does not exist: {out_path}. Run the pipeline first."
        )

    rejected_ids, rejected_count = _load_rejected_ids(out_path / "rejected.csv")
    superseded_ids, replaces_map, superseded_count = _load_superseded_data(
        out_path / "superseded.csv"
    )
    checks_by_app, rule_areas_by_app = _load_rule_checks_by_app(
        out_path / "rule_checks.csv"
    )
    raw_drafts = _load_drafts_jsonl(out_path / "drafts.jsonl")

    warnings: list[str] = []
    current_by_id: dict[str, Application] = {}
    areas: Mapping[str, Area] = {}

    in_path = Path(input_dir)
    apps_file = in_path / "applications.jsonl"
    areas_file = in_path / "areas.json"
    if not apps_file.is_file() or not areas_file.is_file():
        raise ReviewDataError(
            f"Input directory '{in_path}' must contain applications.jsonl and areas.json."
        )

    try:
        areas, _as_of, _slot_tz = load_areas(areas_file)
        applications, _ingest_rejects = read_applications(apps_file)
        current_apps, _resolved_superseded, _possible_dups = resolve(applications)
        current_by_id = {app.application_id: app for app in current_apps}
    except (IngestError, FileNotFoundError) as exc:
        raise ReviewDataError(f"Could not load input dataset: {exc}") from exc

    area_labels = {
        area.area_id: f"{area.name} ({area.status})"
        for area in areas.values()
    }

    # Duplicate-ID rejects (e.g. line 70 of APP-41327) still leave the first line in current_by_id.
    non_current_ids = superseded_ids | (rejected_ids - set(current_by_id.keys()))
    items: list[ReviewListItem] = []
    details_by_id: dict[str, ApplicationDetail] = {}
    skipped_non_current: list[str] = []

    for draft in raw_drafts:
        app_id = draft["application_id"]
        if app_id in non_current_ids:
            skipped_non_current.append(app_id)
            continue

        app_obj = current_by_id.get(app_id)
        if app_obj is not None:
            requested = tuple(dict.fromkeys(app_obj.requested_areas))
        else:
            requested = tuple(rule_areas_by_app.get(app_id, ()))

        app_checks = tuple(checks_by_app.get(app_id, ()))
        outcomes, check_counts, rule_summary = _summarise_rule_checks(app_checks)

        drafted_by = draft["drafted_by"] or "unknown"
        model = draft["model"]
        source_label = f"{drafted_by} ({model})" if model else drafted_by

        items.append(
            ReviewListItem(
                application_id=app_id,
                requested_areas=requested,
                suggested_areas=draft["suggested_area_ids"],
                tags=draft["tags"],
                needs_review=draft["needs_review"],
                rule_outcomes=outcomes,
                rule_check_counts=check_counts,
                rule_summary=rule_summary,
                drafted_by=drafted_by,
                model=model,
                source_label=source_label,
            )
        )

        has_guardian = bool(
            app_obj is not None
            and isinstance(app_obj.guardian, dict)
            and str(app_obj.guardian.get("name", "")).strip()
        )
        details_by_id[app_id] = ApplicationDetail(
            application_id=app_id,
            applicant_name=app_obj.applicant_name if app_obj is not None else "",
            submitted_at=app_obj.submitted_at if app_obj is not None else "",
            channel=app_obj.channel if app_obj is not None else "",
            requested_areas=requested,
            area_labels=area_labels,
            suggested_areas=draft["suggested_areas"],
            tags=draft["tags"],
            summary=draft["summary"],
            evidence=_pair_evidence_with_source(draft["evidence"], app_obj),
            questions_for_staff=draft["questions_for_staff"],
            needs_review=draft["needs_review"],
            review_reasons=draft["review_reasons"],
            drafted_by=drafted_by,
            model=model,
            source_label=source_label,
            experience=app_obj.experience if app_obj is not None else "",
            project_idea=app_obj.project_idea if app_obj is not None else "",
            availability_timezone=(
                app_obj.availability_timezone if app_obj is not None else None
            ),
            availability_windows=(
                tuple(dict(w) for w in app_obj.availability_windows)
                if app_obj is not None
                else ()
            ),
            availability_notes=app_obj.availability_notes if app_obj is not None else "",
            inductions=(
                tuple(dict(ind) for ind in app_obj.inductions)
                if app_obj is not None
                else ()
            ),
            has_guardian=has_guardian,
            rule_checks=app_checks,
            replaces_ids=replaces_map.get(app_id, ()),
        )

    if skipped_non_current:
        warnings.append(
            f"Excluded {len(skipped_non_current)} rejected/superseded ID(s) found in drafts.jsonl: "
            + ", ".join(skipped_non_current[:10])
        )

    draft_id_set = {item.application_id for item in items}
    current_id_set = set(current_by_id.keys())
    if draft_id_set != current_id_set:
        missing_in_drafts = sorted(current_id_set - draft_id_set)
        extra_in_drafts = sorted(draft_id_set - current_id_set)
        parts: list[str] = []
        if missing_in_drafts:
            parts.append(f"{len(missing_in_drafts)} current application(s) lack a draft")
        if extra_in_drafts:
            parts.append(f"{len(extra_in_drafts)} draft ID(s) are absent from current applications")
        warnings.append(
            "Input applications and output drafts differ (" + "; ".join(parts) + ")."
        )

    missing_checks = [item.application_id for item in items if item.application_id not in checks_by_app]
    if missing_checks:
        warnings.append(
            f"{len(missing_checks)} drafted application(s) have no rows in rule_checks.csv."
        )

    area_choices: list[str] = list(areas.keys())
    seen_areas = set(area_choices)
    for item in items:
        for area_id in (*item.requested_areas, *item.suggested_areas):
            if area_id not in seen_areas:
                seen_areas.add(area_id)
                area_choices.append(area_id)

    tag_choices: list[str] = list(TAGS)
    seen_tags = set(tag_choices)
    for item in items:
        for tag in item.tags:
            if tag not in seen_tags:
                seen_tags.add(tag)
                tag_choices.append(tag)

    return ReviewDataset(
        items=tuple(items),
        rejected_count=rejected_count,
        superseded_count=superseded_count,
        available_areas=tuple(area_choices),
        available_tags=tuple(tag_choices),
        warnings=tuple(warnings),
        details_by_id=details_by_id,
    )


def filter_review_items(
    items: Sequence[ReviewListItem],
    filters: ReviewFilters,
) -> list[ReviewListItem]:
    """Return a deterministic filtered list without mutating `items`."""
    if filters.needs_review not in {"all", "needs_review", "clear"}:
        raise ReviewDataError(f"Invalid needs_review filter: {filters.needs_review!r}")
    if filters.area_scope not in {"any", "requested", "suggested"}:
        raise ReviewDataError(f"Invalid area_scope filter: {filters.area_scope!r}")

    selected_areas = set(filters.areas)
    selected_tags = set(filters.tags)
    selected_outcomes = set(filters.rule_outcomes)
    search_needle = filters.search_query.strip().casefold()

    matched: list[ReviewListItem] = []
    for item in items:
        if search_needle and search_needle not in item.application_id.casefold():
            continue
        if filters.needs_review == "needs_review" and not item.needs_review:
            continue
        if filters.needs_review == "clear" and item.needs_review:
            continue

        if selected_areas:
            if filters.area_scope == "requested":
                item_areas = set(item.requested_areas)
            elif filters.area_scope == "suggested":
                item_areas = set(item.suggested_areas)
            else:
                item_areas = set(item.requested_areas) | set(item.suggested_areas)
            if not (item_areas & selected_areas):
                continue

        if selected_tags and not (set(item.tags) & selected_tags):
            continue

        if selected_outcomes and not (set(item.rule_outcomes) & selected_outcomes):
            continue

        matched.append(item)

    return matched


def compute_review_analytics(dataset: ReviewDataset) -> ReviewAnalytics:
    """Compute reliable aggregate counts from current `ReviewDataset` without inventing metrics."""
    needs_review_count = sum(1 for item in dataset.items if item.needs_review)
    not_flagged_count = len(dataset.items) - needs_review_count

    rule_row_counts: dict[str, int] = {outcome: 0 for outcome in RESULTS}
    apps_with_fail = 0
    apps_with_unclear = 0
    req_counts: dict[str, int] = defaultdict(int)
    sug_counts: dict[str, int] = defaultdict(int)
    source_counts: dict[str, int] = defaultdict(int)

    for item in dataset.items:
        for outcome in RESULTS:
            rule_row_counts[outcome] += item.rule_check_counts.get(outcome, 0)
        if item.rule_check_counts.get("fail", 0) > 0:
            apps_with_fail += 1
        if item.rule_check_counts.get("unclear", 0) > 0:
            apps_with_unclear += 1
        for aid in item.requested_areas:
            req_counts[aid] += 1
        for aid in item.suggested_areas:
            sug_counts[aid] += 1
        source_counts[item.source_label] += 1

    ordered_req = tuple(sorted(req_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    ordered_sug = tuple(sorted(sug_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    ordered_src = tuple(sorted(source_counts.items(), key=lambda kv: (-kv[1], kv[0])))

    return ReviewAnalytics(
        total_current=len(dataset.items),
        rejected_count=dataset.rejected_count,
        superseded_count=dataset.superseded_count,
        needs_review_count=needs_review_count,
        not_flagged_count=not_flagged_count,
        rule_row_counts=rule_row_counts,
        apps_with_rule_fail=apps_with_fail,
        apps_with_rule_unclear=apps_with_unclear,
        requested_area_counts=ordered_req,
        suggested_area_counts=ordered_sug,
        draft_source_counts=ordered_src,
    )


@dataclass(frozen=True)
class DecisionChangeStatus:
    """Comparison between current application/draft hashes and the latest saved decision."""

    has_decision: bool
    app_changed: bool
    draft_changed: bool
    legacy_app_missing: bool
    legacy_draft_missing: bool
    current_app_fingerprint: str
    current_draft_fingerprint: str

    @property
    def any_changed(self) -> bool:
        """Return True when either stored non-empty fingerprint differs from current content."""
        return self.app_changed or self.draft_changed

    @property
    def has_legacy_missing(self) -> bool:
        """Return True when a prior decision lacked one or both recorded fingerprints."""
        return self.legacy_app_missing or self.legacy_draft_missing


def _canonical_sha256(payload: Any) -> str:
    """Serialize `payload` deterministically as compact UTF-8 JSON and return SHA-256 hex."""
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _canonical_mapping_list(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Copy a sequence of mappings into plain dicts for canonical JSON hashing."""
    return [{str(k): v for k, v in item.items()} for item in items]


def compute_application_fingerprint(detail: ApplicationDetail) -> str:
    """Compute a deterministic SHA-256 hash of non-PII application content and rule checks."""
    payload = {
        "application_id": detail.application_id,
        "applicant_name": detail.applicant_name,
        "submitted_at": detail.submitted_at,
        "channel": detail.channel,
        "requested_areas": list(detail.requested_areas),
        "experience": detail.experience,
        "project_idea": detail.project_idea,
        "availability_timezone": detail.availability_timezone,
        "availability_windows": _canonical_mapping_list(detail.availability_windows),
        "availability_notes": detail.availability_notes,
        "inductions": _canonical_mapping_list(detail.inductions),
        "has_guardian": bool(detail.has_guardian),
        "replaces_ids": list(detail.replaces_ids),
        "rule_checks": [
            {
                "area_id": row.area_id,
                "check": row.check,
                "result": row.result,
                "detail": row.detail,
            }
            for row in detail.rule_checks
        ],
    }
    return _canonical_sha256(payload)


def compute_draft_fingerprint(detail: ApplicationDetail) -> str:
    """Compute a deterministic SHA-256 hash of generated draft content (excluding source PII/text)."""
    payload = {
        "application_id": detail.application_id,
        "tags": list(detail.tags),
        "summary": detail.summary,
        "suggested_areas": _canonical_mapping_list(detail.suggested_areas),
        "evidence": [
            {"field": ev.field, "quote": ev.quote}
            for ev in detail.evidence
        ],
        "questions_for_staff": list(detail.questions_for_staff),
        "needs_review": bool(detail.needs_review),
        "review_reasons": list(detail.review_reasons),
        "drafted_by": detail.drafted_by,
        "model": detail.model,
    }
    return _canonical_sha256(payload)


def compare_decision_fingerprints(
    latest_decision: DecisionRecord | None,
    detail: ApplicationDetail,
) -> DecisionChangeStatus:
    """Compare the latest decision's stored SHA-256 hashes against current detail content."""
    current_app_fp = compute_application_fingerprint(detail)
    current_draft_fp = compute_draft_fingerprint(detail)
    if latest_decision is None:
        return DecisionChangeStatus(
            has_decision=False,
            app_changed=False,
            draft_changed=False,
            legacy_app_missing=False,
            legacy_draft_missing=False,
            current_app_fingerprint=current_app_fp,
            current_draft_fingerprint=current_draft_fp,
        )

    stored_app_fp = latest_decision.app_fingerprint.strip()
    stored_draft_fp = latest_decision.draft_fingerprint.strip()
    legacy_app_missing = not stored_app_fp
    legacy_draft_missing = not stored_draft_fp
    app_changed = bool(stored_app_fp) and (stored_app_fp != current_app_fp)
    draft_changed = bool(stored_draft_fp) and (stored_draft_fp != current_draft_fp)
    return DecisionChangeStatus(
        has_decision=True,
        app_changed=app_changed,
        draft_changed=draft_changed,
        legacy_app_missing=legacy_app_missing,
        legacy_draft_missing=legacy_draft_missing,
        current_app_fingerprint=current_app_fp,
        current_draft_fingerprint=current_draft_fp,
    )
