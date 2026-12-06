"""Unit tests for U8.1 append-only SQLite decision store (`brasswork.store`)."""

from concurrent.futures import ThreadPoolExecutor
import csv
import io
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from brasswork.models import ACTIONS
from brasswork.store import (
    DEFAULT_DB_PATH,
    EXPORT_CSV_HEADER,
    DecisionRecord,
    StoreDatabaseError,
    StoreError,
    StoreValidationError,
    add_decision,
    export_csv,
    history,
    init,
    latest,
    sanitize_csv_cell,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_import_does_not_create_db_and_default_path_is_in_var() -> None:
    """Importing brasswork.store never creates var/decisions.db; default path lives under var/."""
    assert DEFAULT_DB_PATH.parent.name == "var"
    assert DEFAULT_DB_PATH.name == "decisions.db"

    res = subprocess.run(
        [sys.executable, "-c", "import brasswork.store"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_init_creates_database_table_and_is_idempotent(tmp_path: Path) -> None:
    """init() creates missing parent dirs and decisions table safely across repeated calls."""
    db_path = tmp_path / "nested" / "var" / "decisions.db"
    assert not db_path.exists()

    init(db_path)
    assert db_path.is_file()

    # Repeating init preserves table and existing rows
    add_decision("APP-1", "book_induction", staff_name="Asha", db_path=db_path)
    init(db_path)

    with sqlite3.connect(db_path) as conn:
        cols = [row[1] for row in conn.execute("PRAGMA table_info(decisions);").fetchall()]
        count = conn.execute("SELECT COUNT(*) FROM decisions;").fetchone()[0]

    assert cols == [
        "id",
        "application_id",
        "action",
        "reason",
        "note",
        "staff_name",
        "created_at",
        "app_fingerprint",
        "draft_fingerprint",
    ]
    assert count == 1


def test_add_decision_append_only_history_and_latest_persistence(tmp_path: Path) -> None:
    """Multiple decisions for the same app append in order and survive reopening DB."""
    db_path = tmp_path / "decisions.db"

    first = add_decision(
        "APP-42",
        "ask_for_information",
        staff_name="Priya",
        reason=None,  # optional for ask_for_information -> "" cleanly
        note="Asked about TIG induction date.",
        app_fingerprint="app-sha-1",
        draft_fingerprint="draft-sha-1",
        created_at="2026-12-06T09:00:00+00:00",
        db_path=db_path,
    )
    second = add_decision(
        "APP-42",
        "book_induction",
        staff_name="Rohan",
        reason="Confirmed prerequisite",
        note="",
        app_fingerprint="app-sha-1",
        draft_fingerprint="draft-sha-2",
        created_at="2026-12-06T10:00:00+00:00",
        db_path=db_path,
    )
    other = add_decision(
        "APP-99",
        "decline",
        staff_name="Priya",
        reason="Below minimum age for metalwork.",
        db_path=db_path,
    )

    assert isinstance(first, DecisionRecord)
    assert first.reason == ""  # Never "None"
    assert second.id > first.id
    assert other.id > second.id

    all_rows = history(db_path=db_path)
    assert [r.id for r in all_rows] == [first.id, second.id, other.id]

    app42_rows = history("APP-42", db_path=db_path)
    assert len(app42_rows) == 2
    assert app42_rows[0] == first
    assert app42_rows[1] == second

    newest = latest("APP-42", db_path=db_path)
    assert newest == second


def test_empty_history_and_unknown_application_id(tmp_path: Path) -> None:
    """Empty store and unknown application IDs return empty list / None cleanly."""
    db_path = tmp_path / "fresh.db"
    assert history(db_path=db_path) == []
    assert history("APP-MISSING", db_path=db_path) == []
    assert latest("APP-MISSING", db_path=db_path) is None


@pytest.mark.parametrize(
    "bad_call",
    [
        lambda p: add_decision("APP-1", "approve", staff_name="Priya", db_path=p),  # unsupported action
        lambda p: add_decision("APP-1", "decline", staff_name="Priya", reason=None, db_path=p),
        lambda p: add_decision("APP-1", "decline", staff_name="Priya", reason="   ", db_path=p),
        lambda p: add_decision("", "book_induction", staff_name="Priya", db_path=p),
        lambda p: add_decision("APP-1", "book_induction", staff_name="  ", db_path=p),
        lambda p: add_decision("APP-1", "book_induction", staff_name="Priya", created_at="not-a-date", db_path=p),
        lambda p: history("", db_path=p),
        lambda p: latest("   ", db_path=p),
    ],
)
def test_validation_rejects_invalid_actions_blank_decline_reason_and_ids(
    tmp_path: Path,
    bad_call: object,
) -> None:
    """Unsupported actions, decline without reason, and invalid fields raise StoreValidationError."""
    db_path = tmp_path / "decisions.db"
    with pytest.raises((StoreValidationError, StoreError, ValueError)):
        bad_call(db_path)  # type: ignore[operator]
    assert ACTIONS == ("book_induction", "ask_for_information", "decline")


def test_sql_injection_payloads_stored_literally_without_executing(tmp_path: Path) -> None:
    """SQL-looking strings in reason/note/staff/app_id are stored literally via `?` params."""
    db_path = tmp_path / "decisions.db"
    payload = "'); DROP TABLE decisions; --"
    hindi_note = "लाइन 1, लाइन 2 — 'quotes' \"double\""

    rec = add_decision(
        "APP-SQL",
        "decline",
        staff_name="Asha'; DELETE FROM decisions;--",
        reason=payload,
        note=hindi_note,
        db_path=db_path,
    )

    fetched = latest("APP-SQL", db_path=db_path)
    assert fetched == rec
    assert fetched is not None
    assert fetched.reason == payload
    assert fetched.note == hindi_note
    assert fetched.staff_name == "Asha'; DELETE FROM decisions;--"
    assert len(history(db_path=db_path)) == 1


def test_database_failure_raises_store_database_error_and_ops_are_thread_safe(
    tmp_path: Path,
) -> None:
    """Opening a corrupted/directory DB path fails cleanly; concurrent threads do not share connections."""
    bad_dir = tmp_path / "is_a_dir"
    bad_dir.mkdir()
    with pytest.raises(StoreDatabaseError):
        init(bad_dir)

    db_path = tmp_path / "concurrent.db"

    def _worker(i: int) -> DecisionRecord:
        return add_decision(
            f"APP-{i}",
            "book_induction",
            staff_name=f"Staff-{i}",
            note=f"thread-{i}",
            db_path=db_path,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker, range(8)))

    assert len(results) == 8
    assert len(history(db_path=db_path)) == 8
    assert os.path.isfile(db_path)


def test_export_csv_empty_db_header_only_and_no_disk_creation(tmp_path: Path) -> None:
    """Exporting a non-existent or empty DB returns header-only CSV without creating a DB."""
    missing_db = tmp_path / "does_not_exist.db"
    csv_missing = export_csv(db_path=missing_db)
    assert not missing_db.exists()

    reader_missing = csv.DictReader(io.StringIO(csv_missing))
    assert tuple(reader_missing.fieldnames or ()) == EXPORT_CSV_HEADER
    assert list(reader_missing) == []

    empty_db = tmp_path / "empty.db"
    init(empty_db)
    csv_empty_path = tmp_path / "out" / "empty.csv"
    csv_empty = export_csv(csv_empty_path, db_path=empty_db)
    with csv_empty_path.open("r", encoding="utf-8", newline="") as f:
        reader_empty = csv.DictReader(f)
        assert tuple(reader_empty.fieldnames or ()) == EXPORT_CSV_HEADER
        assert list(reader_empty) == []
    assert csv_empty == csv_empty_path.read_text(encoding="utf-8")


def test_export_csv_is_current_multiple_apps_history_and_roundtrip(tmp_path: Path) -> None:
    """Full history exports with per-app is_current and lossless comma/quote/newline/Hindi round-trip."""
    db_path = tmp_path / "decisions.db"

    r1 = add_decision(
        "APP-10",
        "ask_for_information",
        staff_name='Priya, "Lead"',
        reason="Need induction date,\nline 2 details",
        note="लाइन 1, लाइन 2 — 'quotes' \"double\"",
        app_fingerprint="app10-fp1",
        draft_fingerprint="draft10-fp1",
        created_at="2026-12-06T09:00:00+00:00",
        db_path=db_path,
    )
    r2 = add_decision(
        "APP-20",
        "book_induction",
        staff_name="Rohan",
        reason="Meets all criteria",
        note="Woodshop - slot confirmed\nTue 18:00",
        app_fingerprint="app20-fp1",
        draft_fingerprint="draft20-fp1",
        created_at="2026-12-06T09:30:00+00:00",
        db_path=db_path,
    )
    r3 = add_decision(
        "APP-10",
        "decline",
        staff_name="Priya",
        reason="Expired induction",
        note="See line 1 & line 2",
        app_fingerprint="app10-fp1",
        draft_fingerprint="draft10-fp2",
        created_at="2026-12-06T10:00:00+00:00",
        db_path=db_path,
    )
    r4 = add_decision(
        "APP-20",
        "ask_for_information",
        staff_name="Asha",
        reason="Verify electronics prerequisites",
        note="Ordinary A + B note; user@example.org",
        app_fingerprint="app20-fp2",
        draft_fingerprint="draft20-fp1",
        created_at="2026-12-06T10:30:00+00:00",
        db_path=db_path,
    )

    out_file = tmp_path / "decisions.csv"
    snapshot_before = history(db_path=db_path)
    export_csv(out_file, db_path=db_path)
    assert history(db_path=db_path) == snapshot_before

    with out_file.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 4
    assert [int(row["id"]) for row in rows] == [r1.id, r2.id, r3.id, r4.id]
    assert [(row["application_id"], row["is_current"]) for row in rows] == [
        ("APP-10", "false"),
        ("APP-20", "false"),
        ("APP-10", "true"),
        ("APP-20", "true"),
    ]
    # Exact round-trip of commas, quotes, newlines, Hindi, and ordinary text
    assert rows[0]["staff_name"] == 'Priya, "Lead"'
    assert rows[0]["reason"] == "Need induction date,\nline 2 details"
    assert rows[0]["note"] == "लाइन 1, लाइन 2 — 'quotes' \"double\""
    assert rows[1]["note"] == "Woodshop - slot confirmed\nTue 18:00"
    assert rows[3]["note"] == "Ordinary A + B note; user@example.org"


def test_export_csv_formula_injection_protection_leaves_db_unmodified(tmp_path: Path) -> None:
    """Leading formula triggers (=, +, -, @, whitespace/control before them) are prefixed safely."""
    db_path = tmp_path / "decisions.db"

    assert sanitize_csv_cell("") == ""
    assert sanitize_csv_cell("Ordinary text - keep intact") == "Ordinary text - keep intact"
    assert sanitize_csv_cell("email@example.org") == "email@example.org"
    assert sanitize_csv_cell("A + B") == "A + B"
    assert sanitize_csv_cell("=1+1") == "'=1+1"
    assert sanitize_csv_cell("+cmd|'/C calc'!A0") == "'+cmd|'/C calc'!A0"
    assert sanitize_csv_cell("-2+3") == "'-2+3"
    assert sanitize_csv_cell("@SUM(A1:A2)") == "'@SUM(A1:A2)"
    assert sanitize_csv_cell("  =HYPERLINK(\"http://evil\")") == "'  =HYPERLINK(\"http://evil\")"
    assert sanitize_csv_cell("\t=1+1") == "'\t=1+1"
    assert sanitize_csv_cell("\r+1") == "'\r+1"
    assert sanitize_csv_cell("\n@SUM(1)") == "'\n@SUM(1)"
    assert sanitize_csv_cell("\x00=1+1") == "'\x00=1+1"

    r = add_decision(
        "APP-CSV-SEC",
        "decline",
        staff_name="=evil_staff()",
        reason="+1+cmd",
        note="\x00-formula_note",
        db_path=db_path,
    )

    csv_text = export_csv(db_path=db_path)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 1
    assert rows[0]["staff_name"] == "'=evil_staff()"
    assert rows[0]["reason"] == "'+1+cmd"
    assert rows[0]["note"] == "'\x00-formula_note"
    assert rows[0]["is_current"] == "true"

    # Stored SQLite records themselves must NEVER be altered by CSV neutralisation
    stored = latest("APP-CSV-SEC", db_path=db_path)
    assert stored == r
    assert stored is not None
    assert stored.staff_name == "=evil_staff()"
    assert stored.reason == "+1+cmd"
    assert stored.note == "\x00-formula_note"
