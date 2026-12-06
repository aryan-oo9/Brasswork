"""Tests for brasswork.writers."""

import csv
from pathlib import Path

from brasswork.models import Reject, RuleResult
from brasswork.writers import (
    REJECTED_HEADER,
    RULE_CHECKS_HEADER,
    SUPERSEDED_HEADER,
    write_drafts,
    write_rejected,
    write_rule_checks,
    write_superseded,
)


def test_write_rejected_writes_header_and_rows(tmp_path: Path) -> None:
    """write_rejected writes exact CSV header and preserves row fields."""
    out_file = tmp_path / "nested" / "rejected.csv"
    rejects = [
        Reject(line_number=38, application_id="APP-99744", reason="missing contact"),
        Reject(line_number=156, application_id="", reason="invalid JSON"),
    ]

    returned = write_rejected(out_file, rejects)

    assert returned == out_file
    with out_file.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))

    assert rows == [
        list(REJECTED_HEADER),
        ["38", "APP-99744", "missing contact"],
        ["156", "", "invalid JSON"],
    ]


def test_write_rejected_empty_list_writes_header_only(tmp_path: Path) -> None:
    """Empty rejection list produces a valid CSV containing only the header."""
    out_file = tmp_path / "rejected.csv"

    write_rejected(out_file, [])

    with out_file.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))

    assert rows == [["line_number", "application_id", "reason"]]


def test_write_rejected_quotes_commas_quotes_newlines_and_unicode(
    tmp_path: Path,
) -> None:
    """Commas, quotes, newlines, and non-ASCII text round-trip safely."""
    out_file = tmp_path / "rejected.csv"
    reason = 'bad field, contains "quotes",\nnewline and हिंदी'
    write_rejected(out_file, [Reject(line_number=5, application_id="APP-5", reason=reason)])

    with out_file.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert rows == [
        {
            "line_number": "5",
            "application_id": "APP-5",
            "reason": reason,
        }
    ]


def test_write_superseded_header_deterministic_order_and_quoting(
    tmp_path: Path,
) -> None:
    """write_superseded writes sorted rows with exact header and safe CSV quoting."""
    out_file = tmp_path / "superseded.csv"
    pairs = [
        ("APP-76366", "APP-24485"),
        ('APP-"2"', "APP,9"),
    ]

    returned = write_superseded(out_file, pairs)

    assert returned == out_file
    with out_file.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))

    assert rows == [
        list(SUPERSEDED_HEADER),
        ['APP-"2"', "APP,9"],
        ["APP-76366", "APP-24485"],
    ]


def test_write_superseded_empty_writes_header_only(tmp_path: Path) -> None:
    """Empty superseded list writes header row only."""
    out_file = tmp_path / "superseded.csv"
    write_superseded(out_file, [])

    with out_file.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))

    assert rows == [["application_id", "replaced_by"]]


def test_write_rule_checks_header_order_quoting_and_empty(tmp_path: Path) -> None:
    """write_rule_checks writes exact header, preserves order, and quotes commas."""
    out_file = tmp_path / "rule_checks.csv"
    results = [
        RuleResult("APP-1", "ELEC", "area_open", "pass", "Electronics, bench is open"),
        RuleResult("APP-1", "ELEC", "age", "fail", 'age 15; stated "19"'),
    ]

    returned = write_rule_checks(out_file, results)
    assert returned == out_file

    with out_file.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))

    assert rows == [
        list(RULE_CHECKS_HEADER),
        ["APP-1", "ELEC", "area_open", "pass", "Electronics, bench is open"],
        ["APP-1", "ELEC", "age", "fail", 'age 15; stated "19"'],
    ]

    empty_file = tmp_path / "empty_rule_checks.csv"
    write_rule_checks(empty_file, [])
    with empty_file.open("r", encoding="utf-8", newline="") as handle:
        empty_rows = list(csv.reader(handle))
    assert empty_rows == [["application_id", "area_id", "check", "result", "detail"]]


def test_write_drafts_writes_utf8_jsonl_deterministically(tmp_path: Path) -> None:
    """write_drafts preserves UTF-8 text and exact JSONL lines per draft."""
    import json

    out_file = tmp_path / "drafts.jsonl"
    drafts = [
        {
            "application_id": "APP-1",
            "tags": ["electronics"],
            "summary": "हिंदी और español text.",
            "suggested_areas": [],
            "evidence": [],
            "questions_for_staff": [],
            "needs_review": True,
            "review_reasons": ["non-Latin script"],
            "drafted_by": "offline",
            "model": "",
        }
    ]

    write_drafts(out_file, drafts)
    lines = out_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert "हिंदी" in lines[0]
    assert json.loads(lines[0]) == drafts[0]
