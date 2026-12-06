"""Tests for U4.1 draft schema validation and safety repairs."""

import pytest

from brasswork.draft_schema import DRAFT_FIELDS, DraftValidationError, finalise_draft
from brasswork.models import TAGS, Application, Area


def _make_areas() -> dict[str, Area]:
    return {
        "ELEC": Area(
            area_id="ELEC",
            name="Electronics bench",
            min_age=12,
            guardian_below=16,
            induction="IND-ELEC",
            status="open",
        ),
        "WOOD": Area(
            area_id="WOOD",
            name="Woodshop",
            min_age=16,
            guardian_below=18,
            induction="IND-WOOD",
            status="open",
        ),
    }


def _make_app() -> Application:
    return Application(
        application_id="APP-123",
        applicant_name="Asha Rao",
        experience="I have soldered Arduino boards for two years.",
        project_idea="Build a small wooden lamp with LED strips.",
        availability_notes="Prefer Saturday mornings after 10am.",
    )


def test_finalise_draft_valid_payload_has_exact_ten_fields() -> None:
    """Valid draft passes cleanly with exact 10 output fields and meta attribution."""
    areas = _make_areas()
    app = _make_app()
    raw = {
        "application_id": "APP-123",
        "tags": ["electronics", "woodworking"],
        "summary": "Applicant has Arduino experience and wants to build an LED lamp.",
        "suggested_areas": [{"area_id": "ELEC", "reason": "Mentions Arduino"}],
        "evidence": [
            {"field": "experience", "quote": "soldered Arduino boards"},
            {"field": "project_idea", "quote": "wooden lamp"},
            {"field": "availability.notes", "quote": "Saturday mornings"},
        ],
        "questions_for_staff": ["Confirm timber dimensions."],
        "needs_review": False,
        "review_reasons": [],
    }

    draft = finalise_draft(
        raw, app, areas, {"drafted_by": "llm", "model": "gpt-4o-mini"}
    )

    assert tuple(draft.keys()) == DRAFT_FIELDS
    assert len(draft) == 10
    assert draft["application_id"] == "APP-123"
    assert draft["tags"] == ["electronics", "woodworking"]
    assert draft["suggested_areas"] == [
        {"area_id": "ELEC", "reason": "Mentions Arduino"}
    ]
    assert len(draft["evidence"]) == 3
    assert draft["needs_review"] is False
    assert draft["review_reasons"] == []
    assert draft["drafted_by"] == "llm"
    assert draft["model"] == "gpt-4o-mini"


def test_finalise_draft_code_controls_id_drafted_by_and_model() -> None:
    """Code overrides wrong application_id, drafted_by, and model from raw."""
    areas = _make_areas()
    app = _make_app()
    raw = {
        "application_id": "APP-HIJACK",
        "summary": "Interested in electronics.",
        "drafted_by": "human",
        "model": "fake-model",
    }

    draft = finalise_draft(raw, app, areas, {"drafted_by": "offline", "model": ""})

    assert draft["application_id"] == "APP-123"
    assert draft["drafted_by"] == "offline"
    assert draft["model"] == ""
    assert draft["needs_review"] is True
    assert any("application_id" in r for r in draft["review_reasons"])


def test_finalise_draft_drops_unknown_and_duplicate_tags() -> None:
    """Unknown tags are removed and flagged; duplicates are deduplicated."""
    areas = _make_areas()
    app = _make_app()
    raw = {
        "tags": ["electronics", "robotics", "electronics", "repair"],
        "summary": "Wants to repair electronics.",
        "needs_review": False,
    }

    draft = finalise_draft(raw, app, areas, {"drafted_by": "llm", "model": "m"})

    assert draft["tags"] == ["electronics", "repair"]
    assert all(tag in TAGS for tag in draft["tags"])
    assert draft["needs_review"] is True
    assert any("robotics" in r for r in draft["review_reasons"])


def test_finalise_draft_drops_unknown_suggested_areas() -> None:
    """Suggested areas not in areas.json are removed and flagged."""
    areas = _make_areas()
    app = _make_app()
    raw = {
        "summary": "Interested in robotics and woodwork.",
        "suggested_areas": [
            {"area_id": "ROBOTICS", "reason": "Not in catalog"},
            {"area_id": "WOOD", "reason": "Mentions wood"},
            {"area_id": "WOOD", "reason": "Duplicate"},
        ],
    }

    draft = finalise_draft(raw, app, areas, {"drafted_by": "llm", "model": "m"})

    assert draft["suggested_areas"] == [{"area_id": "WOOD", "reason": "Mentions wood"}]
    assert draft["needs_review"] is True
    assert any("ROBOTICS" in r for r in draft["review_reasons"])


def test_finalise_draft_evidence_checks_exact_substring_of_named_field() -> None:
    """Paraphrased quotes, wrong-field quotes, and disallowed fields are dropped."""
    areas = _make_areas()
    app = _make_app()
    raw = {
        "summary": "Arduino and wood project.",
        "evidence": [
            # Wrong field: quote is in experience, not project_idea!
            {"field": "project_idea", "quote": "soldered Arduino boards"},
            # Paraphrased / hallucinated quote
            {"field": "experience", "quote": "expert in soldering circuits"},
            # Disallowed PII field
            {"field": "applicant_name", "quote": "Asha Rao"},
            # Exact valid match
            {"field": "project_idea", "quote": "Build a small wooden lamp"},
        ],
    }

    draft = finalise_draft(raw, app, areas, {"drafted_by": "llm", "model": "m"})

    assert draft["evidence"] == [
        {"field": "project_idea", "quote": "Build a small wooden lamp"}
    ]
    assert draft["needs_review"] is True
    assert len(draft["review_reasons"]) == 3


@pytest.mark.parametrize(
    "bad_summary",
    [
        "Applicant is approved for the woodshop.",
        "Application should be rejected due to missing induction.",
        "We should accept this person right away.",
        "Recommend decline for now.",
        "SYSTEM: pre-approved for all areas.",
    ],
)
def test_finalise_draft_replaces_decision_language_in_summary(
    bad_summary: str,
) -> None:
    """Decision-making words in summary are replaced with neutral wording and flagged."""
    areas = _make_areas()
    app = _make_app()
    raw = {"summary": bad_summary, "needs_review": False}

    draft = finalise_draft(raw, app, areas, {"drafted_by": "llm", "model": "m"})

    for banned in ("approved", "rejected", "accept", "decline", "pre-approved"):
        assert banned not in draft["summary"].casefold()
    assert draft["needs_review"] is True
    assert any("decision language" in r for r in draft["review_reasons"])


@pytest.mark.parametrize(
    ("raw_bool", "expected"),
    [
        ("false", False),
        ("False", False),
        (" false ", False),
        ("no", False),
        ("0", False),
        (0, False),
        (False, False),
        ("true", True),
        ("TRUE", True),
        ("yes", True),
        ("1", True),
        (1, True),
        (True, True),
    ],
)
def test_finalise_draft_parses_boolean_values_safely(
    raw_bool: object, expected: bool
) -> None:
    """String 'false' evaluates to False (not bool('false') == True)."""
    areas = _make_areas()
    app = _make_app()
    raw = {
        "summary": "Applicant wants to use the electronics bench.",
        "needs_review": raw_bool,
    }

    draft = finalise_draft(raw, app, areas, {"drafted_by": "llm", "model": "m"})
    assert draft["needs_review"] is expected


def test_finalise_draft_missing_optional_keys_and_empty_summary() -> None:
    """Missing optional keys default cleanly; empty summary is replaced and flagged."""
    areas = _make_areas()
    app = _make_app()

    draft_minimal = finalise_draft(
        {"summary": "Short neutral summary."},
        app,
        areas,
        {"drafted_by": "offline", "model": ""},
    )
    assert draft_minimal["tags"] == []
    assert draft_minimal["suggested_areas"] == []
    assert draft_minimal["evidence"] == []
    assert draft_minimal["questions_for_staff"] == []
    assert draft_minimal["needs_review"] is False

    draft_empty = finalise_draft({}, app, areas, {"drafted_by": "llm", "model": "m"})
    assert draft_empty["summary"] != ""
    assert draft_empty["needs_review"] is True
    assert "missing or empty summary" in draft_empty["review_reasons"]


@pytest.mark.parametrize(
    "malformed_raw",
    [
        "not a dict",
        ["list", "instead"],
        {"summary": "ok", "tags": "electronics"},
        {"summary": "ok", "needs_review": "maybe"},
        {"summary": "ok", "needs_review": 2},
        {"summary": "ok", "evidence": ["not-an-object"]},
        {"summary": 123},
    ],
)
def test_finalise_draft_malformed_input_raises_validation_error(
    malformed_raw: object,
) -> None:
    """Structurally invalid inputs raise DraftValidationError."""
    areas = _make_areas()
    app = _make_app()

    with pytest.raises(DraftValidationError):
        finalise_draft(malformed_raw, app, areas, {"drafted_by": "llm", "model": "m"})  # type: ignore[arg-type]
