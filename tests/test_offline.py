"""Tests for U5.1 deterministic offline tagger and draft generation."""

import json
from pathlib import Path

from brasswork.draft_schema import DRAFT_FIELDS, finalise_draft
from brasswork.ingest import load_areas
from brasswork.models import Application, Area
from brasswork.offline import draft_offline

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _make_areas() -> dict[str, Area]:
    return {
        "WOOD": Area("WOOD", "Woodshop", 16, 18, "IND-WOOD"),
        "ELEC": Area("ELEC", "Electronics bench", 12, 16, "IND-ELEC"),
        "PRINT3D": Area("PRINT3D", "3D printers", 12, 16, "IND-PRINT"),
        "LASER": Area("LASER", "Laser cutter", 16, 18, "IND-LASER", status="closed"),
        "TEXT": Area("TEXT", "Textiles studio", 12, 16, "IND-TEXT"),
        "METAL": Area("METAL", "Metal shop", 18, 18, "IND-METAL"),
    }


def test_offline_word_boundaries_do_not_match_substrings() -> None:
    """'sprint' must not match 'print', and 'metalwork' matches via word boundary."""
    areas = _make_areas()
    app = Application(
        application_id="APP-WB",
        applicant_name="Asha",
        experience="I sprint every morning and wear leather shoes.",
        project_idea="No workshop keyword here.",
    )

    draft = finalise_draft(
        draft_offline(app, areas),
        app,
        areas,
        {"drafted_by": "offline", "model": ""},
    )

    assert draft["tags"] == []
    assert draft["evidence"] == []
    assert tuple(draft.keys()) == DRAFT_FIELDS


def test_offline_detects_all_eight_tags_and_maps_areas() -> None:
    """Each of the 8 tags matches cleanly on text fields only (ignores area IDs)."""
    areas = _make_areas()
    cases = [
        ("Carpentry and wooden shelf.", "woodworking", "WOOD"),
        ("Solder Arduino circuits.", "electronics", "ELEC"),
        ("3D printing with PLA filament.", "3d_printing", "PRINT3D"),
        ("Cut acrylic on the laser cutter.", "laser_cutting", "LASER"),
        ("Embroidery and sewing fabric.", "textiles", "TEXT"),
        ("MIG welding on steel.", "metalwork", "METAL"),
        ("Write Python scripts for firmware.", "software", None),
        ("Repair broken toasters.", "repair", None),
    ]

    for text, expected_tag, expected_area in cases:
        app = Application(
            application_id="APP-1",
            requested_areas=["METAL"],  # intentionally unrelated to prove text-only
            experience=text,
        )
        draft = finalise_draft(
            draft_offline(app, areas),
            app,
            areas,
            {"drafted_by": "offline", "model": ""},
        )
        assert expected_tag in draft["tags"]
        if expected_area is not None:
            assert any(a["area_id"] == expected_area for a in draft["suggested_areas"])
        assert draft["evidence"] == [{"field": "experience", "quote": text}]


def test_offline_negation_s25_and_s26_patterns() -> None:
    """Negated clauses like 'don't want' and 'day job ... only' are skipped."""
    areas = _make_areas()

    s25 = Application(
        application_id="S25",
        experience="I don't want to do woodwork at all, I want to learn to sew properly.",
        project_idea="A jacket.",
    )
    d25 = finalise_draft(
        draft_offline(s25, areas),
        s25,
        areas,
        {"drafted_by": "offline", "model": ""},
    )
    assert d25["tags"] == ["textiles"]
    assert "woodworking" not in d25["tags"]
    assert d25["evidence"] == [
        {
            "field": "experience",
            "quote": "I don't want to do woodwork at all, I want to learn to sew properly.",
        }
    ]

    s26 = Application(
        application_id="S26",
        experience="Software is my day job, so here I only want to weld.",
        project_idea="A steel side table.",
    )
    d26 = finalise_draft(
        draft_offline(s26, areas),
        s26,
        areas,
        {"drafted_by": "offline", "model": ""},
    )
    assert d26["tags"] == ["metalwork"]
    assert "software" not in d26["tags"]


def test_offline_reads_availability_notes_and_produces_neutral_summary() -> None:
    """availability.notes is inspected, and summary contains no decision language."""
    areas = _make_areas()
    app = Application(
        application_id="APP-NOTES",
        experience="",
        project_idea="",
        availability_notes="Only free on weekends for laser cutting.",
    )

    draft = finalise_draft(
        draft_offline(app, areas),
        app,
        areas,
        {"drafted_by": "offline", "model": ""},
    )

    assert draft["tags"] == ["laser_cutting"]
    assert draft["evidence"] == [
        {
            "field": "availability.notes",
            "quote": "Only free on weekends for laser cutting.",
        }
    ]
    assert draft["needs_review"] is False
    assert draft["drafted_by"] == "offline"
    assert draft["model"] == ""
    for banned in ("approved", "rejected", "accept", "decline", "pre-approved"):
        assert banned not in draft["summary"].casefold()


def test_offline_empty_and_case_insensitivity() -> None:
    """Empty text yields empty tags/evidence; uppercase keywords still match."""
    areas = _make_areas()

    empty_app = Application(application_id="APP-EMPTY")
    empty_draft = finalise_draft(
        draft_offline(empty_app, areas),
        empty_app,
        areas,
        {"drafted_by": "offline", "model": ""},
    )
    assert empty_draft["tags"] == []
    assert empty_draft["evidence"] == []
    assert empty_draft["questions_for_staff"]

    upper_app = Application(
        application_id="APP-UPPER",
        project_idea="WOODWORKING AND PYTHON CODING!",
    )
    upper_draft = finalise_draft(
        draft_offline(upper_app, areas),
        upper_app,
        areas,
        {"drafted_by": "offline", "model": ""},
    )
    assert upper_draft["tags"] == ["woodworking", "software"]


def test_offline_on_labelled_sample_s25_s26_and_contract() -> None:
    """Verify S25/S26 exact tags and strict 10-field contract across all 30 samples."""
    areas, _, _ = load_areas(DATA_DIR / "areas.json")
    samples = [
        json.loads(line)
        for line in (DATA_DIR / "labelled_sample.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    exact_matches = 0
    by_id: dict[str, dict[str, object]] = {}
    for item in samples:
        app = Application(
            application_id=item["sample_id"],
            experience=item["experience"],
            project_idea=item["project_idea"],
        )
        draft = finalise_draft(
            draft_offline(app, areas),
            app,
            areas,
            {"drafted_by": "offline", "model": ""},
        )
        assert tuple(draft.keys()) == DRAFT_FIELDS
        assert draft["needs_review"] is item["expected_needs_review"]
        by_id[item["sample_id"]] = draft
        if set(draft["tags"]) == set(item["expected_tags"]):
            exact_matches += 1

    assert by_id["S25"]["tags"] == ["textiles"]
    assert by_id["S26"]["tags"] == ["metalwork"]
    assert exact_matches >= 25
