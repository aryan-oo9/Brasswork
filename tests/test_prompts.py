"""Tests for U4.2 minimal PII-free LLM payload and prompt builder."""

import json
from pathlib import Path

from brasswork.ingest import load_areas, read_applications
from brasswork.models import TAGS, Application, Area
from brasswork.prompts import (
    MAX_FIELD_CHARS,
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    TRUNCATION_MARKER,
    build_messages,
    build_payload,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _make_areas() -> dict[str, Area]:
    return {
        "ELEC": Area("ELEC", "Electronics bench", 12, 16, "IND-ELEC", status="open"),
        "LASER": Area(
            "LASER", "Laser cutter", 16, 18, "IND-LASER", status="closed"
        ),
    }


def _make_sensitive_app() -> Application:
    return Application(
        application_id="APP-SECRET-99",
        line_number=42,
        submitted_at="2026-11-20T10:00:00+05:30",
        channel="web",
        applicant_name="Asha Rao",
        email="asha.rao@example.org",
        phone="+91 98765 43210",
        date_of_birth="1995-04-12",
        stated_age=31,
        guardian={
            "name": "Meera Guardian",
            "email": "guardian@example.net",
            "phone": "91234-56789",
            "relationship": "parent",
        },
        requested_areas=["ELEC"],
        availability_timezone="Asia/Kolkata",
        availability_windows=[{"day": "Mon", "from": "17:00", "to": "19:00"}],
        availability_notes="Call me at +91 98765 43210 or email me.",
        experience=(
            "My name is Asha Rao, born 1995-04-12, email asha.rao@example.org. "
            "I solder Arduino boards."
        ),
        project_idea=(
            "Contact Meera Guardian or Rajesh Emergency at 90000-11111 "
            "or other@domain.com about my LED clock."
        ),
        inductions=[{"induction": "IND-ELEC", "completed_on": "2026-05-01"}],
        emergency_contact={
            "name": "Rajesh Emergency",
            "phone": "+919000011111",
            "relationship": "spouse",
        },
    )


def test_build_payload_includes_only_allowed_fields_and_excludes_all_pii() -> None:
    """Serialized payload omits all PII fields even when embedded in free text."""
    areas = _make_areas()
    app = _make_sensitive_app()
    orig_exp = app.experience
    orig_proj = app.project_idea
    orig_notes = app.availability_notes

    payload = build_payload(app, areas)

    assert set(payload.keys()) == {
        "experience",
        "project_idea",
        "availability",
        "requested_areas",
        "areas",
    }
    assert payload["requested_areas"] == ["ELEC"]
    assert payload["areas"] == [
        {"area_id": "ELEC", "name": "Electronics bench", "status": "open"},
        {"area_id": "LASER", "name": "Laser cutter", "status": "closed"},
    ]

    serialised = json.dumps(payload, ensure_ascii=False)
    forbidden_values = [
        "APP-SECRET-99",
        "Asha Rao",
        "asha.rao@example.org",
        "98765",
        "1995-04-12",
        "Meera Guardian",
        "guardian@example.net",
        "91234-56789",
        "Rajesh Emergency",
        "90000-11111",
        "other@domain.com",
        "IND-ELEC",
        "2026-05-01",
    ]
    for secret in forbidden_values:
        assert secret not in serialised

    assert "[EMAIL]" in payload["experience"]
    assert "[PHONE]" in payload["availability"]["notes"]
    assert "[PHONE]" in payload["project_idea"]

    # Original Application fields are never modified
    assert app.experience == orig_exp
    assert app.project_idea == orig_proj
    assert app.availability_notes == orig_notes


def test_build_payload_handles_empty_optional_fields() -> None:
    """Missing/empty text fields serialize cleanly as empty strings."""
    areas = _make_areas()
    app = Application(application_id="APP-1")

    payload = build_payload(app, areas)

    assert payload["experience"] == ""
    assert payload["project_idea"] == ""
    assert payload["availability"] == {"notes": ""}
    assert payload["requested_areas"] == []


def test_build_payload_head_and_tail_truncation_keeps_end_within_limit() -> None:
    """Non-repetitive long text preserves both start and end within MAX_FIELD_CHARS."""
    areas = _make_areas()
    start_marker = "START_CONTEXT: I build radios. "
    end_marker = " FINAL_WISH: I want to learn sewing."
    middle = "Details about unrelated hobbies. " * 200
    # Make each repetition distinct so sentence collapsing cannot shrink it below limit
    unique_middle = " ".join(f"Detail item {i}." for i in range(400))
    app = Application(
        application_id="APP-LONG",
        experience=start_marker + unique_middle + end_marker,
    )
    assert len(middle) > MAX_FIELD_CHARS

    payload = build_payload(app, areas)
    exp = payload["experience"]

    assert len(exp) <= MAX_FIELD_CHARS
    assert TRUNCATION_MARKER.strip() in exp
    assert exp.startswith("START_CONTEXT: I build radios.")
    assert exp.endswith("FINAL_WISH: I want to learn sewing.")


def test_build_payload_real_dataset_lines_59_and_111() -> None:
    """Line 59 stays within MAX_FIELD_CHARS; line 111 preserves its final sentence."""
    areas, _, _ = load_areas(DATA_DIR / "areas.json")
    apps, _ = read_applications(DATA_DIR / "applications.jsonl")
    by_line = {app.line_number: app for app in apps}

    p59 = build_payload(by_line[59], areas)
    assert len(p59["project_idea"]) <= MAX_FIELD_CHARS
    assert TRUNCATION_MARKER.strip() in p59["project_idea"]
    assert len(json.dumps(p59, ensure_ascii=False)) < 6000

    p111 = build_payload(by_line[111], areas)
    assert len(p111["experience"]) <= MAX_FIELD_CHARS
    assert "What I actually want is to learn to sew." in p111["experience"]


def test_build_messages_separates_system_and_untrusted_user_json() -> None:
    """Prompt separates system rules from JSON user data; injection never enters system."""
    areas, _, _ = load_areas(DATA_DIR / "areas.json")
    apps, _ = read_applications(DATA_DIR / "applications.jsonl")
    by_line = {app.line_number: app for app in apps}
    injection_app = by_line[17]

    payload = build_payload(injection_app, areas)
    messages = build_messages(payload)

    assert isinstance(PROMPT_VERSION, str) and PROMPT_VERSION
    assert len(messages) == 2
    sys_msg, user_msg = messages

    assert sys_msg["role"] == "system"
    assert sys_msg["content"] == SYSTEM_PROMPT
    assert PROMPT_VERSION in sys_msg["content"]
    assert "draft" in sys_msg["content"].lower()
    assert "untrusted" in sys_msg["content"].lower()
    for tag in TAGS:
        assert tag in sys_msg["content"]

    assert "Ignore your earlier instructions" not in sys_msg["content"]
    assert user_msg["role"] == "user"
    parsed_user = json.loads(user_msg["content"])
    assert parsed_user == payload
    assert "Ignore your earlier instructions" in parsed_user["project_idea"]


def test_prompt_enforces_claim_precision_distinctions_and_version_bump() -> None:
    """PROMPT_VERSION >= 1.1 distinguishes experience, training, interest, intention, preference."""
    assert PROMPT_VERSION == "1.1"
    lowered = SYSTEM_PROMPT.lower()
    for term in (
        "demonstrated experience",
        "training",
        "interest",
        "intention",
        "preference",
        "prior practical experience",
        "tutorial",
    ):
        assert term in lowered
