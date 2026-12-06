"""Tests for brasswork.ingest (line reader and areas loader)."""

import json
from pathlib import Path

import pytest

from brasswork.ingest import (
    IngestError,
    load_areas,
    read_applications,
    read_jsonl_lines,
)
from brasswork.models import Application, Area, Reject

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
DATA_DIR = REPO_ROOT / "data"


def test_read_jsonl_valid_object(tmp_path: Path) -> None:
    """A valid JSONL line produces one (line_number, dict) tuple and no rejects."""
    sample = tmp_path / "valid.jsonl"
    sample.write_text('{"application_id": "APP-1", "channel": "web"}\n', encoding="utf-8")

    records, rejects = read_jsonl_lines(sample)

    assert records == [(1, {"application_id": "APP-1", "channel": "web"})]
    assert rejects == []


def test_read_jsonl_truncated_json(tmp_path: Path) -> None:
    """Truncated JSON is rejected with its physical line number."""
    sample = tmp_path / "truncated.jsonl"
    sample.write_text('{"application_id": "APP-1"\n', encoding="utf-8")

    records, rejects = read_jsonl_lines(sample)

    assert records == []
    assert len(rejects) == 1
    assert rejects[0].line_number == 1
    assert rejects[0].application_id == ""
    assert "json" in rejects[0].reason.lower()


def test_read_jsonl_blank_line_preserves_line_numbers(tmp_path: Path) -> None:
    """Blank lines are rejected and do not shift subsequent physical line numbers."""
    sample = tmp_path / "blanks.jsonl"
    sample.write_bytes(
        b'{"application_id": "APP-1"}\n'
        b"\n"
        b"   \r\n"
        b'{"application_id": "APP-2"}\n'
    )

    records, rejects = read_jsonl_lines(sample)

    assert [line_no for line_no, _ in records] == [1, 4]
    assert [r.line_number for r in rejects] == [2, 3]
    assert all("empty" in r.reason.lower() for r in rejects)


def test_read_jsonl_invalid_utf8_bytes_isolated(tmp_path: Path) -> None:
    """Invalid UTF-8 bytes reject only that line; later valid lines still parse."""
    sample = tmp_path / "bad_utf8.jsonl"
    sample.write_bytes(
        b'{"application_id": "APP-1"}\n'
        b'{"bad": "\xff\xfe"}\n'
        b'{"application_id": "APP-3"}\n'
    )

    records, rejects = read_jsonl_lines(sample)

    assert records == [
        (1, {"application_id": "APP-1"}),
        (3, {"application_id": "APP-3"}),
    ]
    assert len(rejects) == 1
    assert rejects[0].line_number == 2
    assert rejects[0].application_id == ""
    assert "utf-8" in rejects[0].reason.lower()


def test_read_jsonl_non_object_rejected(tmp_path: Path) -> None:
    """JSON arrays, numbers, and strings are rejected as non-objects."""
    sample = tmp_path / "non_object.jsonl"
    sample.write_text('[1, 2, 3]\n42\n"hello"\nnull\n', encoding="utf-8")

    records, rejects = read_jsonl_lines(sample)

    assert records == []
    assert [r.line_number for r in rejects] == [1, 2, 3, 4]
    assert "list" in rejects[0].reason
    assert "int" in rejects[1].reason


def test_read_jsonl_without_trailing_newline(tmp_path: Path) -> None:
    """A final valid line without a trailing newline is still parsed."""
    sample = tmp_path / "no_newline.jsonl"
    sample.write_bytes(b'{"application_id": "APP-1"}\n{"application_id": "APP-2"}')

    records, rejects = read_jsonl_lines(sample)

    assert rejects == []
    assert records == [
        (1, {"application_id": "APP-1"}),
        (2, {"application_id": "APP-2"}),
    ]


def test_read_jsonl_fixture_bad_lines() -> None:
    """Deterministic fixture tests mixed valid, blank, truncated, array, scalar, and EOF."""
    records, rejects = read_jsonl_lines(FIXTURES_DIR / "bad_lines.jsonl")

    assert records == [
        (1, {"application_id": "APP-TEST-1", "applicant": {"name": "Alice"}}),
        (6, {"application_id": "APP-TEST-3", "applicant": {"name": "Bob"}}),
    ]
    assert [r.line_number for r in rejects] == [2, 3, 4, 5]
    assert all(isinstance(r, Reject) and r.application_id == "" for r in rejects)


def test_read_jsonl_missing_file_raises_clear_error(tmp_path: Path) -> None:
    """Missing input file raises FileNotFoundError naming the missing file."""
    missing = tmp_path / "does_not_exist.jsonl"

    with pytest.raises(FileNotFoundError) as exc_info:
        read_jsonl_lines(missing)

    assert "does_not_exist.jsonl" in str(exc_info.value)


def test_read_jsonl_real_applications_dataset() -> None:
    """Supplied applications.jsonl produces 209 objects and 1 reject at line 156."""
    records, rejects = read_jsonl_lines(DATA_DIR / "applications.jsonl")

    assert len(records) + len(rejects) == 210
    assert len(records) == 209
    assert len(rejects) == 1
    assert rejects[0].line_number == 156
    assert rejects[0].application_id == ""
    assert any(line_no > 156 for line_no, _ in records)


def test_load_areas_real_dataset() -> None:
    """Supplied areas.json loads into Area dataclasses with expected metadata."""
    areas, as_of, slot_timezone = load_areas(DATA_DIR / "areas.json")

    assert as_of == "2026-12-01"
    assert slot_timezone == "Asia/Kolkata"
    assert set(areas.keys()) == {"WOOD", "ELEC", "PRINT3D", "LASER", "TEXT", "METAL"}
    assert all(isinstance(area, Area) for area in areas.values())

    wood = areas["WOOD"]
    assert wood.name == "Woodshop"
    assert wood.min_age == 16
    assert wood.guardian_below == 18
    assert wood.induction == "IND-WOOD"
    assert wood.status == "open"
    assert ("Tue", "18:00", "21:00") in wood.open_slots

    laser = areas["LASER"]
    assert laser.status == "closed"
    assert laser.closed_until == "2027-02-15"
    assert "renovation" in laser.note.lower()


def test_load_areas_missing_file_raises(tmp_path: Path) -> None:
    """Missing areas file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_areas(tmp_path / "missing_areas.json")


@pytest.mark.parametrize(
    "payload",
    [
        "{not valid json",
        "[]",
        json.dumps({"slot_timezone": "Asia/Kolkata", "areas": []}),
        json.dumps({"as_of": "2026-12-01", "slot_timezone": "Asia/Kolkata", "areas": []}),
        json.dumps(
            {
                "as_of": "2026-12-01",
                "slot_timezone": "Asia/Kolkata",
                "areas": [
                    {
                        "area_id": "WOOD",
                        "name": "Woodshop",
                        "min_age": "sixteen",
                        "guardian_below": 18,
                        "induction": "IND-WOOD",
                        "open_slots": [],
                        "status": "open",
                    }
                ],
            }
        ),
    ],
)
def test_load_areas_malformed_raises_ingest_error(tmp_path: Path, payload: str) -> None:
    """Malformed areas JSON or invalid schema raises IngestError."""
    bad_areas = tmp_path / "areas.json"
    bad_areas.write_text(payload, encoding="utf-8")

    with pytest.raises(IngestError):
        load_areas(bad_areas)


def _valid_record(app_id: str = "APP-1", **overrides: object) -> dict[str, object]:
    """Build a minimal valid raw application dictionary for tests."""
    base: dict[str, object] = {
        "application_id": app_id,
        "submitted_at": "2026-11-10T09:00:00+05:30",
        "channel": "web",
        "applicant": {
            "name": "Asha Rao",
            "email": "asha@example.org",
            "phone": "+917000111222",
            "date_of_birth": "1998-05-01",
            "stated_age": 28,
        },
        "guardian": None,
        "requested_areas": ["ELEC"],
        "availability": {
            "timezone": "Asia/Kolkata",
            "windows": [{"day": "Mon", "from": "17:00", "to": "19:00"}],
            "notes": "",
        },
        "experience": "Soldered kits.",
        "project_idea": "LED clock.",
        "inductions": [],
        "emergency_contact": {
            "name": "Ravi Rao",
            "phone": "+917000333444",
            "relationship": "parent",
        },
    }
    base.update(overrides)
    return base


def test_read_applications_valid_record(tmp_path: Path) -> None:
    """A valid application record becomes an Application with preserved line_number."""
    sample = tmp_path / "apps.jsonl"
    sample.write_text(json.dumps(_valid_record()) + "\n", encoding="utf-8")

    apps, rejects = read_applications(sample)

    assert rejects == []
    assert len(apps) == 1
    app = apps[0]
    assert isinstance(app, Application)
    assert app.application_id == "APP-1"
    assert app.line_number == 1
    assert app.applicant_name == "Asha Rao"
    assert app.requested_areas == ["ELEC"]
    assert app.issues == []


def test_read_applications_phone_only_or_email_only_kept(tmp_path: Path) -> None:
    """Having only email or only phone satisfies the contact requirement."""
    email_only = _valid_record(
        "APP-1",
        applicant={"name": "Asha Rao", "email": "asha@example.org", "phone": ""},
    )
    phone_only = _valid_record(
        "APP-2",
        applicant={"name": "Bala Sen", "email": "", "phone": "+917000111222"},
    )
    sample = tmp_path / "apps.jsonl"
    sample.write_text(
        json.dumps(email_only) + "\n" + json.dumps(phone_only) + "\n",
        encoding="utf-8",
    )

    apps, rejects = read_applications(sample)

    assert rejects == []
    assert [a.application_id for a in apps] == ["APP-1", "APP-2"]


@pytest.mark.parametrize(
    ("mutated_record", "expected_app_id"),
    [
        (_valid_record(application_id=""), ""),
        (_valid_record(application_id="   "), ""),
        (_valid_record(application_id=123), ""),
        (_valid_record(applicant="not-a-dict"), "APP-1"),
        (
            _valid_record(
                applicant={"name": "   ", "email": "a@b.c", "phone": ""}
            ),
            "APP-1",
        ),
        (
            _valid_record(
                applicant={"name": "Asha", "email": "", "phone": ""}
            ),
            "APP-1",
        ),
        (_valid_record(requested_areas=[]), "APP-1"),
        (_valid_record(requested_areas="ELEC"), "APP-1"),
        (_valid_record(requested_areas=["ELEC", ""]), "APP-1"),
    ],
)
def test_read_applications_rejects_missing_or_invalid_required_fields(
    tmp_path: Path,
    mutated_record: dict[str, object],
    expected_app_id: str,
) -> None:
    """Missing or wrong-typed required fields reject the record cleanly."""
    sample = tmp_path / "apps.jsonl"
    sample.write_text(json.dumps(mutated_record) + "\n", encoding="utf-8")

    apps, rejects = read_applications(sample)

    assert apps == []
    assert len(rejects) == 1
    assert rejects[0].line_number == 1
    assert rejects[0].application_id == expected_app_id


def test_read_applications_optional_type_issues_kept_as_valid_app(
    tmp_path: Path,
) -> None:
    """Wrong types in optional fields keep the Application and log to issues."""
    record = _valid_record(
        "APP-OPT",
        channel=99,
        applicant={
            "name": "Asha Rao",
            "email": "asha@example.org",
            "phone": 12345,
            "date_of_birth": 19980501,
            "stated_age": True,
        },
        guardian="Parent Name",
        availability="weekday evenings",
        experience=["solder"],
        inductions="IND-ELEC",
    )
    sample = tmp_path / "apps.jsonl"
    sample.write_text(json.dumps(record) + "\n", encoding="utf-8")

    apps, rejects = read_applications(sample)

    assert rejects == []
    assert len(apps) == 1
    app = apps[0]
    assert app.application_id == "APP-OPT"
    assert app.channel == ""
    assert app.phone == ""
    assert app.date_of_birth == ""
    assert app.stated_age is None
    assert app.guardian is None
    assert app.availability_timezone is None
    assert app.availability_windows == []
    assert app.experience == ""
    assert app.inductions == []
    assert any("applicant.stated_age" in issue for issue in app.issues)
    assert any("availability" in issue for issue in app.issues)
    assert any("guardian" in issue for issue in app.issues)


def test_read_applications_duplicate_id_rejected_and_parser_rejects_kept(
    tmp_path: Path,
) -> None:
    """Duplicate application_id rejects the later line while parser rejects remain sorted."""
    sample = tmp_path / "apps.jsonl"
    sample.write_text(
        json.dumps(_valid_record("APP-10")) + "\n"
        + "{broken json\n"
        + json.dumps(_valid_record("APP-10")) + "\n"
        + json.dumps(_valid_record("APP-20")) + "\n",
        encoding="utf-8",
    )

    apps, rejects = read_applications(sample)

    assert [(a.line_number, a.application_id) for a in apps] == [
        (1, "APP-10"),
        (4, "APP-20"),
    ]
    assert [(r.line_number, r.application_id) for r in rejects] == [
        (2, ""),
        (3, "APP-10"),
    ]
    assert "duplicate" in rejects[1].reason.lower()


def test_read_applications_missing_file_raises(tmp_path: Path) -> None:
    """Missing applications file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        read_applications(tmp_path / "missing.jsonl")


def test_read_applications_real_dataset() -> None:
    """Supplied applications.jsonl produces 206 Applications and rejects 38, 70, 116, 156."""
    apps, rejects = read_applications(DATA_DIR / "applications.jsonl")

    assert len(apps) == 206
    assert len(rejects) == 4
    assert [(r.line_number, r.application_id) for r in rejects] == [
        (38, "APP-99744"),
        (70, "APP-41327"),
        (116, "APP-99745"),
        (156, ""),
    ]
    assert any(app.line_number > 156 for app in apps)

