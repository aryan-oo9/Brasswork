"""Strict Pydantic schema validation and safety normalization for draft replies."""

from collections.abc import Mapping
from datetime import date
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from brasswork.models import TAGS, Application, Area
from brasswork.signals import application_review_reasons

_ALLOWED_TAGS: frozenset[str] = frozenset(TAGS)
_MAX_SUMMARY_CHARS: int = 500
_NEUTRAL_DECISION_SUMMARY: str = (
    "Summary replaced because the draft contained decision-making language; "
    "please review the original application."
)
_NEUTRAL_EMPTY_SUMMARY: str = (
    "No summary was generated; please review the original application."
)
_DECISION_LANGUAGE_RE = re.compile(
    r"\b(?:pre-?approved|approved|approve|approval|rejected|reject|"
    r"accepted|accept|declined|decline)\b",
    re.IGNORECASE,
)

DRAFT_FIELDS: tuple[str, ...] = (
    "application_id",
    "tags",
    "summary",
    "suggested_areas",
    "evidence",
    "questions_for_staff",
    "needs_review",
    "review_reasons",
    "drafted_by",
    "model",
)


class DraftValidationError(ValueError):
    """Raised when raw draft input cannot be parsed into a valid draft structure."""


class SuggestedArea(BaseModel):
    """One suggested makerspace area and its justification."""

    model_config = ConfigDict(extra="ignore")

    area_id: str
    reason: str = ""

    @field_validator("area_id", "reason", mode="before")
    @classmethod
    def _require_str(cls, value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError("must be a string")
        return value.strip()


class EvidenceItem(BaseModel):
    """One verbatim quote extracted from a safe applicant text field."""

    model_config = ConfigDict(extra="ignore")

    field: str
    quote: str

    @field_validator("field", "quote", mode="before")
    @classmethod
    def _require_str(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("must be a string")
        return value


class RawDraft(BaseModel):
    """Pydantic model validating raw draft payloads before safety repairs."""

    model_config = ConfigDict(extra="ignore")

    application_id: str = ""
    tags: list[str] = Field(default_factory=list)
    summary: str = ""
    suggested_areas: list[SuggestedArea] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    questions_for_staff: list[str] = Field(default_factory=list)
    needs_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)

    @field_validator("application_id", "summary", mode="before")
    @classmethod
    def _coerce_optional_str(cls, value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError("must be a string")
        return value

    @field_validator("tags", "questions_for_staff", "review_reasons", mode="before")
    @classmethod
    def _default_none_to_list(cls, value: Any) -> Any:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("must be a list of strings")
        for item in value:
            if not isinstance(item, str):
                raise ValueError("list items must be strings")
        return value

    @field_validator("suggested_areas", "evidence", mode="before")
    @classmethod
    def _default_none_to_object_list(cls, value: Any) -> Any:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("must be a list")
        return value

    @field_validator("needs_review", mode="before")
    @classmethod
    def _parse_bool_strictly(cls, value: Any) -> bool:
        """Parse booleans safely so string 'false' never evaluates as True."""
        if value is None:
            return False
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            if value in (0, 1):
                return bool(value)
            raise ValueError(f"invalid integer for needs_review: {value!r}")
        if isinstance(value, str):
            cleaned = value.strip().casefold()
            if cleaned in {"true", "yes", "1"}:
                return True
            if cleaned in {"false", "no", "0", ""}:
                return False
            raise ValueError(f"invalid string boolean for needs_review: {value!r}")
        raise ValueError(f"invalid type for needs_review: {type(value).__name__}")


def _clean_tags(
    raw_tags: list[str],
    code_reasons: list[str],
) -> list[str]:
    """Keep only unique tags from the allowed TAGS vocabulary."""
    kept: list[str] = []
    seen: set[str] = set()
    for raw_tag in raw_tags:
        tag = raw_tag.strip()
        if not tag:
            continue
        if tag not in _ALLOWED_TAGS:
            code_reasons.append(f"dropped unknown tag '{tag}'")
            continue
        if tag not in seen:
            seen.add(tag)
            kept.append(tag)
    return kept


def _clean_suggested_areas(
    raw_areas: list[SuggestedArea],
    areas: Mapping[str, Area],
    code_reasons: list[str],
) -> list[dict[str, str]]:
    """Keep only unique suggested areas defined in areas.json."""
    kept: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in raw_areas:
        area_id = item.area_id
        if not area_id or area_id not in areas:
            code_reasons.append(f"dropped unknown suggested area '{area_id}'")
            continue
        if area_id not in seen:
            seen.add(area_id)
            kept.append({"area_id": area_id, "reason": item.reason})
    return kept


def _clean_evidence(
    raw_evidence: list[EvidenceItem],
    app: Application,
    code_reasons: list[str],
) -> list[dict[str, str]]:
    """Keep only evidence whose quote is an exact substring of the named source field."""
    source_fields: dict[str, str] = {
        "experience": app.experience,
        "project_idea": app.project_idea,
        "availability.notes": app.availability_notes,
    }
    kept: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for item in raw_evidence:
        field_name = item.field.strip()
        quote = item.quote
        source_text = source_fields.get(field_name)
        if source_text is None or not quote.strip() or quote not in source_text:
            code_reasons.append(
                f"dropped unverified evidence quote for field '{field_name}'"
            )
            continue
        key = (field_name, quote)
        if key not in seen:
            seen.add(key)
            kept.append({"field": field_name, "quote": quote})
    return kept


def _clean_summary(raw_summary: str, code_reasons: list[str]) -> str:
    """Trim summary, enforce neutrality against decision language, and bound length."""
    summary = " ".join(raw_summary.split())
    if not summary:
        code_reasons.append("missing or empty summary")
        return _NEUTRAL_EMPTY_SUMMARY

    if _DECISION_LANGUAGE_RE.search(summary):
        code_reasons.append("removed decision language from summary")
        return _NEUTRAL_DECISION_SUMMARY

    if len(summary) > _MAX_SUMMARY_CHARS:
        summary = summary[: _MAX_SUMMARY_CHARS - 3].rstrip() + "..."
    return summary


def finalise_draft(
    raw: Mapping[str, Any],
    app: Application,
    areas: Mapping[str, Area],
    meta: Mapping[str, str] | None = None,
    *,
    as_of: str | date | None = None,
    possible_duplicates: Mapping[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Validate a raw draft mapping and enforce all Brasswork safety invariants."""
    if not isinstance(raw, Mapping):
        raise DraftValidationError(
            f"Draft payload must be a JSON object, got {type(raw).__name__}"
        )

    try:
        parsed = RawDraft.model_validate(dict(raw))
    except ValidationError as exc:
        raise DraftValidationError(f"Invalid draft schema: {exc}") from exc

    code_reasons: list[str] = []

    raw_app_id = parsed.application_id.strip()
    if raw_app_id and raw_app_id != app.application_id:
        code_reasons.append(
            f"overrode mismatched application_id '{raw_app_id}'"
        )

    tags = _clean_tags(parsed.tags, code_reasons)
    summary = _clean_summary(parsed.summary, code_reasons)
    suggested_areas = _clean_suggested_areas(
        parsed.suggested_areas, areas, code_reasons
    )
    evidence = _clean_evidence(parsed.evidence, app, code_reasons)
    questions = [
        q.strip() for q in parsed.questions_for_staff if q.strip()
    ]

    meta_map = meta or {}
    effective_as_of = as_of if as_of is not None else meta_map.get("as_of")
    signal_reasons = application_review_reasons(
        app,
        as_of=effective_as_of,
        possible_duplicates=possible_duplicates,
    )

    combined_reasons = list(
        dict.fromkeys(
            [r.strip() for r in parsed.review_reasons if r.strip()]
            + code_reasons
            + signal_reasons
        )
    )
    needs_review = (
        parsed.needs_review or bool(code_reasons) or bool(signal_reasons)
    )

    drafted_by = str(meta_map.get("drafted_by", "offline"))
    model_name = str(meta_map.get("model", ""))

    return {
        "application_id": app.application_id,
        "tags": tags,
        "summary": summary,
        "suggested_areas": suggested_areas,
        "evidence": evidence,
        "questions_for_staff": questions,
        "needs_review": needs_review,
        "review_reasons": combined_reasons,
        "drafted_by": drafted_by,
        "model": model_name,
    }
