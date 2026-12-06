"""Tests for U7.1 review application queue loading, filtering, error handling, and safety."""

import csv
import io
import json
from pathlib import Path
import sys

import pytest
from streamlit.testing.v1 import AppTest

from app import (
    _ACTION_LABELS,
    _APP_LIST_HEIGHT_PX,
    _LIST_CONTAINER_KEY,
    _NAV_CONTAINER_KEY,
    all_decisions_to_table,
    decisions_to_table,
    items_to_table,
    rule_checks_to_table,
)
from brasswork.models import ACTIONS
from brasswork.pipeline import run as run_pipeline
from brasswork.review_data import (
    DecisionChangeStatus,
    ReviewAnalytics,
    ReviewDataError,
    ReviewFilters,
    compare_decision_fingerprints,
    compute_application_fingerprint,
    compute_draft_fingerprint,
    compute_review_analytics,
    default_filters,
    filter_review_items,
    get_application_detail,
    load_review_data,
    parse_app_args,
    parse_db_arg,
)
from brasswork.store import EXPORT_CSV_HEADER, StoreDatabaseError, add_decision, export_csv, history, latest

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = REPO_ROOT / "output"


def _write_review_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Create deterministic input + pipeline output fixtures without PII leakage."""
    in_dir = tmp_path / "inputs"
    out_dir = tmp_path / "outputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    areas_payload = {
        "as_of": "2026-12-01",
        "slot_timezone": "Asia/Kolkata",
        "areas": [
            {
                "area_id": "WOOD",
                "name": "Woodshop",
                "min_age": 18,
                "guardian_below": 18,
                "induction": "IND-WOOD",
                "open_slots": [["Tue", "18:00", "21:00"]],
                "status": "open",
            },
            {
                "area_id": "ELEC",
                "name": "Electronics",
                "min_age": 14,
                "guardian_below": 18,
                "induction": "IND-ELEC",
                "open_slots": [["Sat", "10:00", "13:00"]],
                "status": "open",
            },
            {
                "area_id": "LASER",
                "name": "Laser cutter",
                "min_age": 16,
                "guardian_below": 18,
                "induction": "IND-LASER",
                "open_slots": [["Wed", "17:00", "20:00"]],
                "status": "closed",
            },
        ],
    }
    (in_dir / "areas.json").write_text(json.dumps(areas_payload), encoding="utf-8")

    # Line 1: APP-OLD (superseded by APP-01)
    # Line 2: invalid JSON line (rejected)
    # Line 3: APP-01 (current) - WOOD requested, ELEC suggested, needs_review=True, has fail
    # Line 4: APP-02 (current) - ELEC requested, ELEC suggested, needs_review=False, all pass
    # Line 5: APP-03 (current) - LASER requested, WOOD suggested, needs_review=True, has unclear
    raw_lines = [
        json.dumps(
            {
                "application_id": "APP-OLD",
                "submitted_at": "2026-11-01T09:00:00+05:30",
                "channel": "web",
                "applicant": {
                    "name": "Riya Sen",
                    "email": "riya@example.org",
                    "phone": "+919876543210",
                    "date_of_birth": "1994-03-15",
                },
                "guardian": None,
                "requested_areas": ["WOOD"],
                "availability": {"timezone": "Asia/Kolkata", "windows": [], "notes": ""},
                "experience": "Woodworking.",
                "project_idea": "Shelf.",
                "inductions": [],
            }
        ),
        '{"application_id": "APP-REJ"',
        json.dumps(
            {
                "application_id": "APP-01",
                "submitted_at": "2026-11-10T09:00:00+05:30",
                "channel": "web",
                "applicant": {
                    "name": "Riya Sen",
                    "email": "riya@example.org",
                    "phone": "+919876543210",
                    "date_of_birth": "1994-03-15",
                },
                "guardian": {"name": "Anil Sen", "phone": "+919811112222"},
                "emergency_contact": {"name": "Meera Sen", "phone": "+919833334444"},
                "requested_areas": ["WOOD"],
                "availability": {
                    "timezone": "Asia/Kolkata",
                    "windows": [{"day": "Tue", "from": "18:00", "to": "20:00"}],
                    "notes": "",
                },
                "experience": "I solder Arduino and wood <script>alert(1)</script>.",
                "project_idea": "[link](javascript:alert(1))",
                "inductions": [],
            }
        ),
        json.dumps(
            {
                "application_id": "APP-02",
                "submitted_at": "2026-11-12T09:00:00+05:30",
                "channel": "web",
                "applicant": {
                    "name": "Kabir Das",
                    "email": "kabir@example.org",
                    "phone": "+919800001111",
                    "date_of_birth": "1992-01-10",
                },
                "guardian": None,
                "requested_areas": ["ELEC"],
                "availability": {
                    "timezone": "Asia/Kolkata",
                    "windows": [{"day": "Sat", "from": "10:00", "to": "12:00"}],
                    "notes": "",
                },
                "experience": "Arduino kits.",
                "project_idea": "Clock.",
                "inductions": [{"induction": "IND-ELEC", "completed_on": "2026-06-01"}],
            }
        ),
        json.dumps(
            {
                "application_id": "APP-03",
                "submitted_at": "2026-11-14T09:00:00+05:30",
                "channel": "web",
                "applicant": {
                    "name": "Neha Roy",
                    "email": "neha@example.org",
                    "phone": "+919822223333",
                    "date_of_birth": "1990-07-20",
                },
                "guardian": None,
                "requested_areas": ["LASER"],
                "availability": {"timezone": None, "windows": [], "notes": ""},
                "experience": "Furniture making.",
                "project_idea": "Cabinet.",
                "inductions": [],
            }
        ),
    ]
    (in_dir / "applications.jsonl").write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    with (out_dir / "rejected.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["line_number", "application_id", "reason"])
        w.writerow([2, "APP-REJ", "invalid JSON"])

    with (out_dir / "superseded.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["application_id", "replaced_by"])
        w.writerow(["APP-OLD", "APP-01"])

    with (out_dir / "rule_checks.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["application_id", "area_id", "check", "result", "detail"])
        w.writerow(["APP-01", "WOOD", "area_open", "pass", "open"])
        w.writerow(["APP-01", "WOOD", "age", "pass", "ok"])
        w.writerow(["APP-01", "WOOD", "induction", "fail", "missing"])
        w.writerow(["APP-01", "WOOD", "availability", "pass", "120 min"])
        w.writerow(["APP-02", "ELEC", "area_open", "pass", "open"])
        w.writerow(["APP-02", "ELEC", "age", "pass", "ok"])
        w.writerow(["APP-02", "ELEC", "induction", "pass", "ok"])
        w.writerow(["APP-02", "ELEC", "availability", "pass", "120 min"])
        w.writerow(["APP-03", "LASER", "area_open", "fail", "closed"])
        w.writerow(["APP-03", "LASER", "availability", "unclear", "missing tz"])

    drafts = [
        {
            "application_id": "APP-01",
            "tags": ["electronics", "woodworking"],
            "summary": "Neutralized summary <script>alert(1)</script>.",
            "suggested_areas": [{"area_id": "ELEC", "reason": "Arduino mention"}],
            "evidence": [],
            "questions_for_staff": [],
            "needs_review": True,
            "review_reasons": ["contains HTML or script-like markup"],
            "drafted_by": "llm",
            "model": "test-model",
        },
        {
            "application_id": "APP-02",
            "tags": ["electronics"],
            "summary": "Arduino interest.",
            "suggested_areas": [{"area_id": "ELEC", "reason": "Electronics"}],
            "evidence": [],
            "questions_for_staff": [],
            "needs_review": False,
            "review_reasons": [],
            "drafted_by": "llm",
            "model": "test-model",
        },
        {
            "application_id": "APP-03",
            "tags": ["woodworking"],
            "summary": "Cabinet project.",
            "suggested_areas": [{"area_id": "WOOD", "reason": "Woodshop"}],
            "evidence": [],
            "questions_for_staff": [],
            "needs_review": True,
            "review_reasons": ["closed area note"],
            "drafted_by": "offline",
            "model": "",
        },
    ]
    (out_dir / "drafts.jsonl").write_text(
        "\n".join(json.dumps(d) for d in drafts) + "\n", encoding="utf-8"
    )
    return in_dir, out_dir


def test_load_valid_drafts_rule_checks_counts_and_real_outputs(tmp_path: Path) -> None:
    """Loads current drafts joined with rule checks; counts match real outputs."""
    in_dir, out_dir = _write_review_fixture(tmp_path)
    dataset = load_review_data(in_dir, out_dir)

    assert len(dataset.items) == 3
    assert dataset.rejected_count == 1
    assert dataset.superseded_count == 1
    assert dataset.warnings == ()

    first = dataset.items[0]
    assert first.application_id == "APP-01"
    assert first.requested_areas == ("WOOD",)
    assert first.suggested_areas == ("ELEC",)
    assert first.tags == ("electronics", "woodworking")
    assert first.needs_review is True
    assert first.rule_summary == "3 pass, 1 fail"
    assert first.source_label == "llm (test-model)"

    # Also verify against actual repo data/ + output/ if generated
    if (OUTPUT_DIR / "drafts.jsonl").is_file():
        real_ds = load_review_data(DATA_DIR, OUTPUT_DIR)
        assert len(real_ds.items) == 205
        assert real_ds.rejected_count == 4
        assert real_ds.superseded_count == 1
        assert real_ds.warnings == ()


def test_filters_single_combined_area_scope_and_reset(tmp_path: Path) -> None:
    """All four filter facets work alone and combined without mutating items."""
    in_dir, out_dir = _write_review_fixture(tmp_path)
    dataset = load_review_data(in_dir, out_dir)
    snapshot = dataset.items

    # Default / reset filters
    assert filter_review_items(dataset.items, default_filters()) == list(snapshot)

    # needs_review filter
    flagged = filter_review_items(dataset.items, ReviewFilters(needs_review="needs_review"))
    assert [i.application_id for i in flagged] == ["APP-01", "APP-03"]
    clear = filter_review_items(dataset.items, ReviewFilters(needs_review="clear"))
    assert [i.application_id for i in clear] == ["APP-02"]

    # Area filter distinguishes requested vs suggested vs any
    any_elec = filter_review_items(dataset.items, ReviewFilters(areas=("ELEC",), area_scope="any"))
    req_elec = filter_review_items(dataset.items, ReviewFilters(areas=("ELEC",), area_scope="requested"))
    sug_wood = filter_review_items(dataset.items, ReviewFilters(areas=("WOOD",), area_scope="suggested"))
    assert [i.application_id for i in any_elec] == ["APP-01", "APP-02"]
    assert [i.application_id for i in req_elec] == ["APP-02"]
    assert [i.application_id for i in sug_wood] == ["APP-03"]

    # Tag filter
    wood = filter_review_items(dataset.items, ReviewFilters(tags=("woodworking",)))
    assert [i.application_id for i in wood] == ["APP-01", "APP-03"]

    # Rule-check outcome filter
    unclear = filter_review_items(dataset.items, ReviewFilters(rule_outcomes=("unclear",)))
    assert [i.application_id for i in unclear] == ["APP-03"]
    passing = filter_review_items(dataset.items, ReviewFilters(rule_outcomes=("pass",)))
    assert [i.application_id for i in passing] == ["APP-01", "APP-02"]

    # Combined filters intersect rather than overwrite
    combined = filter_review_items(
        dataset.items,
        ReviewFilters(
            needs_review="needs_review",
            areas=("WOOD",),
            area_scope="requested",
            tags=("electronics",),
            rule_outcomes=("fail",),
        ),
    )
    assert [i.application_id for i in combined] == ["APP-01"]
    assert dataset.items == snapshot

    # Search by application_id combines cleanly with filters (case-insensitive substring)
    searched = filter_review_items(
        dataset.items,
        ReviewFilters(needs_review="needs_review", search_query="app-03"),
    )
    assert [i.application_id for i in searched] == ["APP-03"]

    # Analytics summary counts match deterministic fixture totals
    analytics = compute_review_analytics(dataset)
    assert isinstance(analytics, ReviewAnalytics)
    assert analytics.total_current == 3
    assert analytics.needs_review_count == 2
    assert analytics.not_flagged_count == 1
    assert analytics.apps_with_rule_fail == 2
    assert analytics.apps_with_rule_unclear == 1
    assert dict(analytics.requested_area_counts) == {"ELEC": 1, "LASER": 1, "WOOD": 1}


@pytest.mark.parametrize(
    "missing_name",
    ["drafts.jsonl", "rule_checks.csv", "rejected.csv", "superseded.csv"],
)
def test_missing_output_file_raises_clear_error(tmp_path: Path, missing_name: str) -> None:
    """Missing any of the four required output files fails clearly (never silent partial queue)."""
    in_dir, out_dir = _write_review_fixture(tmp_path)
    (out_dir / missing_name).unlink()

    with pytest.raises(ReviewDataError, match=missing_name):
        load_review_data(in_dir, out_dir)


@pytest.mark.parametrize(
    ("filename", "bad_text", "match"),
    [
        ("drafts.jsonl", "{broken json\n", "Malformed drafts.jsonl"),
        ("drafts.jsonl", '{"application_id": "APP-01", "needs_review": "false"}\n', "strict bool"),
        ("rule_checks.csv", "wrong,header\n", "Malformed CSV 'rule_checks.csv'"),
        (
            "rule_checks.csv",
            "application_id,area_id,check,result,detail\nAPP-01,WOOD,age,maybe,oops\n",
            "invalid rule result",
        ),
        ("rejected.csv", "line_number,application_id\n", "Malformed CSV 'rejected.csv'"),
        ("superseded.csv", "application_id,replaced_by\nONLY_ONE_COL\n", "expected 2 columns"),
    ],
)
def test_malformed_jsonl_or_csv_raises_clear_error(
    tmp_path: Path,
    filename: str,
    bad_text: str,
    match: str,
) -> None:
    """Corrupted JSONL or CSV files fail loudly with ReviewDataError."""
    in_dir, out_dir = _write_review_fixture(tmp_path)
    (out_dir / filename).write_text(bad_text, encoding="utf-8")

    with pytest.raises(ReviewDataError, match=match):
        load_review_data(in_dir, out_dir)


def test_rejected_and_superseded_apps_excluded_and_id_mismatch_warned(
    tmp_path: Path,
) -> None:
    """Rejected/superseded IDs never appear in active drafts and trigger warnings."""
    in_dir, out_dir = _write_review_fixture(tmp_path)
    stale_extra = [
        {
            "application_id": "APP-OLD",
            "tags": ["woodworking"],
            "suggested_areas": [],
            "needs_review": False,
            "drafted_by": "offline",
            "model": "",
        },
        {
            "application_id": "APP-REJ",
            "tags": ["woodworking"],
            "suggested_areas": [],
            "needs_review": False,
            "drafted_by": "offline",
            "model": "",
        },
    ]
    with (out_dir / "drafts.jsonl").open("a", encoding="utf-8") as f:
        for row in stale_extra:
            f.write(json.dumps(row) + "\n")

    dataset = load_review_data(in_dir, out_dir)
    ids = [i.application_id for i in dataset.items]
    assert "APP-OLD" not in ids
    assert "APP-REJ" not in ids
    assert ids == ["APP-01", "APP-02", "APP-03"]
    assert any("Excluded 2 rejected/superseded" in w for w in dataset.warnings)

    # Removing APP-03 from drafts.jsonl warns that current apps and drafts differ
    remaining_drafts = [
        line
        for line in (out_dir / "drafts.jsonl").read_text(encoding="utf-8").splitlines()
        if '"APP-03"' not in line
    ]
    (out_dir / "drafts.jsonl").write_text(
        "\n".join(remaining_drafts) + "\n", encoding="utf-8"
    )
    partial_ds = load_review_data(in_dir, out_dir)
    assert any("1 current application(s) lack a draft" in w for w in partial_ds.warnings)


def test_duplicate_id_rejected_later_line_keeps_first_current_application(
    tmp_path: Path,
) -> None:
    """When line 2 is rejected as a duplicate of line 1, line 1 remains active in the review queue."""
    in_dir, out_dir = _write_review_fixture(tmp_path)
    # Mark APP-02 as also appearing as a duplicate-ID reject in rejected.csv
    with (out_dir / "rejected.csv").open("a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow([99, "APP-02", "duplicate application_id (first seen at line 4)"])

    dataset = load_review_data(in_dir, out_dir)
    ids = [i.application_id for i in dataset.items]
    assert "APP-02" in ids
    assert len(ids) == 3
    assert dataset.warnings == ()


def test_untrusted_text_and_pii_never_exposed_in_list_or_unsafe_html(
    tmp_path: Path,
) -> None:
    """List table omits PII/free text completely and app.py never uses unsafe_allow_html."""
    in_dir, out_dir = _write_review_fixture(tmp_path)
    dataset = load_review_data(in_dir, out_dir)
    df = items_to_table(list(dataset.items))
    rendered_blob = df.to_csv(index=False)

    for forbidden in (
        "riya@example.org",
        "9876543210",
        "1994-03-15",
        "Anil Sen",
        "Meera Sen",
        "<script>",
        "javascript:alert",
    ):
        assert forbidden not in rendered_blob

    app_source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    assert "unsafe_allow_html" not in app_source


def _app_card_buttons(at: AppTest) -> list[object]:
    """Return all currently rendered left-panel application card buttons."""
    return [b for b in at.button if b.key and b.key.startswith("app_item_")]


def _open_detail_in_apptest(
    in_dir: Path,
    out_dir: Path,
    db_path: Path,
    application_id: str,
    monkeypatch: pytest.MonkeyPatch,
) -> AppTest:
    """Launch AppTest with temp DB path and select `application_id` in left panel."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "app.py",
            "--input",
            str(in_dir),
            "--output",
            str(out_dir),
            "--db",
            str(db_path),
        ],
    )
    at = AppTest.from_file(str(REPO_ROOT / "app.py")).run()
    assert not at.exception
    card = next(b for b in at.button if b.key == f"app_item_{application_id}")
    card.click().run()
    assert not at.exception
    return at


def _decision_widgets(at: AppTest) -> tuple[object, object, object, object, object]:
    """Return `(action_radio, staff_input, reason_area, note_area, submit_btn)`."""
    action_radio = next(r for r in at.radio if r.label == "Decision action")
    staff_input = next(t for t in at.text_input if t.label == "Staff name")
    reason_area = next(t for t in at.text_area if t.label.startswith("Reason"))
    note_area = next(t for t in at.text_area if t.label == "Optional note")
    submit_btn = next(b for b in at.button if b.label == "Save decision")
    return action_radio, staff_input, reason_area, note_area, submit_btn


def test_parse_app_args_and_master_detail_review_filters_search_and_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review lands by default, search/filters combine cleanly, and selection updates right pane."""
    in_dir, out_dir = _write_review_fixture(tmp_path)
    parsed_in, parsed_out = parse_app_args(["--input", str(in_dir), "--output", str(out_dir)])
    assert parsed_in == in_dir and parsed_out == out_dir

    db_path = tmp_path / "decisions.db"
    monkeypatch.setattr(
        sys,
        "argv",
        ["app.py", "--input", str(in_dir), "--output", str(out_dir), "--db", str(db_path)],
    )
    at = AppTest.from_file(str(REPO_ROOT / "app.py")).run()
    assert not at.exception

    # 1. Review opens by default with empty selection state and all 3 cards in left panel
    assert at.session_state["active_nav"] == "Review"
    assert [b.key for b in _app_card_buttons(at)] == [
        "app_item_APP-01",
        "app_item_APP-02",
        "app_item_APP-03",
    ]
    assert any("Select an application from the left panel" in i.value for i in at.info)

    # 2. Clicking APP-01 immediately opens details on right panel without a separate button
    next(b for b in at.button if b.key == "app_item_APP-01").click().run()
    assert not at.exception
    assert any("AI DRAFT" in item.value and "NOT A DECISION" in item.value for item in at.info)
    assert list(at.markdown) == []
    code_values = "\n".join(c.value for c in at.code)
    assert "<script>alert(1)</script>" in code_values
    assert "[link](javascript:alert(1))" in code_values
    assert len(at.dataframe) == 1
    assert "[FAIL] fail" in list(at.dataframe[0].value["Result"])

    # 3. Apply combined filters where APP-01 stays in results -> selection stays intact!
    next(r for r in at.radio if r.label == "Needs review status").set_value("needs_review")
    next(m for m in at.multiselect if m.label == "Areas").set_value(["WOOD"])
    next(m for m in at.multiselect if m.label == "Tags").set_value(["electronics"])
    next(m for m in at.multiselect if m.label == "Rule-check outcome").set_value(["fail"])
    at.run()
    assert not at.exception
    assert [b.key for b in _app_card_buttons(at)] == ["app_item_APP-01"]
    assert at.session_state["selected_application_id"] == "APP-01"
    assert any("Application Overview: APP-01" in h.value for h in at.subheader)

    # 4. Filtering out selected APP-01 via search handles state gracefully without crashing
    next(t for t in at.text_input if t.label == "Search by application ID").set_value("APP-03")
    at.run()
    assert not at.exception
    assert _app_card_buttons(at) == []
    assert any("currently hidden by active search" in i.value for i in at.info)

    # 5. Reset filters restores all 3 cards cleanly; clicking APP-03 switches right panel
    next(b for b in at.button if b.key == "btn_reset_filters").click().run()
    assert not at.exception
    assert len(_app_card_buttons(at)) == 3
    next(b for b in at.button if b.key == "app_item_APP-03").click().run()
    assert not at.exception
    assert any("OFFLINE DRAFT" in w.value for w in at.warning)
    assert any("No evidence quotes" in i.value for i in at.info)

    # 6. Stale selection ID -> clean warning, zero crash
    at.session_state["selected_application_id"] = "APP-STALE-999"
    at.run()
    assert not at.exception
    assert any("APP-STALE-999" in w.value for w in at.warning)

    # 7. Missing outputs shows clear staff error instead of unhandled exception
    (out_dir / "drafts.jsonl").unlink()
    at_missing = AppTest.from_file(str(REPO_ROOT / "app.py")).run()
    assert not at_missing.exception
    assert len(at_missing.error) == 1
    assert "drafts.jsonl" in at_missing.error[0].value


def test_top_navigation_analytics_decision_history_and_state_preservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Switching Review / Analytics / Decision History preserves state and never writes decisions."""
    in_dir, out_dir = _write_review_fixture(tmp_path)
    db_path = tmp_path / "decisions.db"
    monkeypatch.setattr(
        sys,
        "argv",
        ["app.py", "--input", str(in_dir), "--output", str(out_dir), "--db", str(db_path)],
    )
    at = AppTest.from_file(str(REPO_ROOT / "app.py")).run()
    assert not at.exception

    # Set filter + select APP-01 in Review
    next(r for r in at.radio if r.label == "Needs review status").set_value("needs_review")
    next(t for t in at.text_input if t.label == "Search by application ID").set_value("APP-0")
    at.run()
    next(b for b in at.button if b.key == "app_item_APP-01").click().run()
    assert at.session_state["selected_application_id"] == "APP-01"

    # Switch to Analytics -> verifies metrics & overview table independently
    next(b for b in at.button if b.key == "nav_Analytics").click().run()
    assert not at.exception
    assert at.session_state["active_nav"] == "Analytics"
    assert [m.label for m in at.metric] == [
        "Current Applications",
        "Needs Review",
        "Not Flagged",
        "Apps With Rule Fail",
    ]
    assert [m.value for m in at.metric] == ["3", "2", "1", "2"]
    assert not db_path.exists()

    # Switch to Decision History with empty DB -> shows empty state + CSV export without creating DB
    next(b for b in at.button if b.key == "nav_Decision_History").click().run()
    assert not at.exception
    assert at.session_state["active_nav"] == "Decision History"
    assert any("No staff decisions recorded yet" in i.value for i in at.info)
    assert len(at.download_button) == 1
    assert at.download_button[0].label == "Export decisions.csv"
    assert not db_path.exists()

    # Return to Review -> previous filter, search query, and selected APP-01 remain preserved!
    next(b for b in at.button if b.key == "nav_Review").click().run()
    assert not at.exception
    assert at.session_state["active_nav"] == "Review"
    assert at.session_state["selected_application_id"] == "APP-01"
    assert next(r for r in at.radio if r.label == "Needs review status").value == "needs_review"
    assert next(t for t in at.text_input if t.label == "Search by application ID").value == "APP-0"
    assert [b.key for b in _app_card_buttons(at)] == ["app_item_APP-01", "app_item_APP-03"]
    assert any("Application Overview: APP-01" in h.value for h in at.subheader)
    assert not db_path.exists()


def test_parse_db_arg_and_decision_form_no_default_no_write_on_view_or_rerun(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Viewing detail, empty state, and ordinary reruns write zero rows and leave action unset."""
    custom_db = tmp_path / "decisions.db"
    assert parse_db_arg(["--db", str(custom_db)]) == custom_db
    default_db = parse_db_arg([])
    assert default_db.parent.name == "var" and default_db.name == "decisions.db"

    in_dir, out_dir = _write_review_fixture(tmp_path)
    at = _open_detail_in_apptest(in_dir, out_dir, custom_db, "APP-01", monkeypatch)

    action_radio, _staff, _reason, _note, _btn = _decision_widgets(at)
    assert list(action_radio.options) == [_ACTION_LABELS[a] for a in ACTIONS]
    assert action_radio.value is None
    assert any("No staff decisions recorded yet" in item.value for item in at.info)
    assert not any("Changed since last decision" in w.value for w in at.warning)

    # Selecting controls, switching pages, clearing selection, and reruns write nothing
    action_radio.set_value("ask_for_information")
    at.run()
    next(b for b in at.button if b.key == "nav_Analytics").click().run()
    next(b for b in at.button if b.key == "nav_Decision_History").click().run()
    next(b for b in at.button if b.key == "nav_Review").click().run()
    next(b for b in at.button if b.key == "btn_clear_selection").click().run()
    at.run()
    assert not at.exception
    assert not custom_db.exists()


def test_sticky_navigation_and_independent_scrollable_list_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sticky nav and bounded scrollable list use keyed CSS selectors cleanly across all tabs."""
    assert 450 <= _APP_LIST_HEIGHT_PX <= 550
    in_dir, out_dir = _write_review_fixture(tmp_path)
    db_path = tmp_path / "decisions.db"
    monkeypatch.setattr(
        sys,
        "argv",
        ["app.py", "--input", str(in_dir), "--output", str(out_dir), "--db", str(db_path)],
    )
    at = AppTest.from_file(str(REPO_ROOT / "app.py")).run()
    assert not at.exception
    assert list(at.markdown) == []

    # Static CSS injected once via st.html and strictly scoped to the two keyed containers
    assert len(at.html) == 1
    css_body = at.html[0].value
    assert f".st-key-{_NAV_CONTAINER_KEY}" in css_body
    assert f".st-key-{_LIST_CONTAINER_KEY}" in css_body
    assert "position: sticky" in css_body
    assert "top: 0" in css_body
    assert "z-index: 990" in css_body
    assert "background-color: #161B22" in css_body
    assert "@media (max-width: 768px)" in css_body

    # Keyed nav stays rendered on Analytics and Decision History without creating decisions.db
    for nav_key in ("nav_Analytics", "nav_Decision_History", "nav_Review"):
        next(b for b in at.button if b.key == nav_key).click().run()
        assert not at.exception
        assert len(at.html) == 1
        assert list(at.markdown) == []
    assert not db_path.exists()


def test_decision_validation_errors_preserve_inputs_and_create_no_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing action, blank staff name, or decline without reason fail validation with zero writes."""
    in_dir, out_dir = _write_review_fixture(tmp_path)
    db_path = tmp_path / "decisions.db"
    at = _open_detail_in_apptest(in_dir, out_dir, db_path, "APP-01", monkeypatch)

    # 1. Submit with no action selected
    _action, staff, _reason, _note, submit_btn = _decision_widgets(at)
    staff.set_value("Asha")
    submit_btn.click().run()
    assert not at.exception
    assert len(at.error) == 1
    assert "no default action is preselected" in at.error[0].value.lower()
    assert not at.success
    assert not db_path.exists()

    # 2. Submit with blank staff name
    action, staff, _reason, note, submit_btn = _decision_widgets(at)
    action.set_value("book_induction")
    staff.set_value("   ")
    note.set_value("Scheduled induction check")
    submit_btn.click().run()
    assert not at.exception
    assert len(at.error) == 1
    assert "staff_name" in at.error[0].value
    assert not at.success
    assert not db_path.exists()
    # Preserved values after error
    action_after, _staff_after, _reason_after, note_after, _ = _decision_widgets(at)
    assert action_after.value == "book_induction"
    assert note_after.value == "Scheduled induction check"

    # 3. Decline without reason
    action, staff, reason, note, submit_btn = _decision_widgets(at)
    action.set_value("decline")
    staff.set_value("Asha")
    reason.set_value("   ")
    note.set_value("Hold note")
    submit_btn.click().run()
    assert not at.exception
    assert len(at.error) == 1
    assert "reason" in at.error[0].value.lower()
    assert not at.success
    assert not db_path.exists()
    action_after, staff_after, _r, note_after, _ = _decision_widgets(at)
    assert action_after.value == "decline"
    assert staff_after.value == "Asha"
    assert note_after.value == "Hold note"


def test_single_submit_creates_one_row_refreshes_ui_and_second_decision_appends_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Submit creates 1 row, reruns don't duplicate, second submit appends oldest-to-newest."""
    in_dir, out_dir = _write_review_fixture(tmp_path)
    db_path = tmp_path / "decisions.db"
    at = _open_detail_in_apptest(in_dir, out_dir, db_path, "APP-01", monkeypatch)

    # First submit: ask_for_information
    action, staff, reason, note, submit_btn = _decision_widgets(at)
    action.set_value("ask_for_information")
    staff.set_value("Priya")
    reason.set_value("Need induction date proof")
    note.set_value("Emailed member")
    submit_btn.click().run()
    assert not at.exception

    rows_after_first = history("APP-01", db_path=db_path)
    assert len(rows_after_first) == 1
    assert rows_after_first[0].action == "ask_for_information"
    assert rows_after_first[0].app_fingerprint != ""
    assert rows_after_first[0].draft_fingerprint != ""
    assert len(at.success) == 1
    assert "ask_for_information" in at.success[0].value
    assert rows_after_first[0].created_at in at.success[0].value
    assert any("Latest Recorded Decision" in t.value for t in at.text)
    assert any("Priya" in t.value for t in at.text)
    assert len(at.dataframe) == 2  # rule checks + history table
    assert list(at.dataframe[1].value["Staff Name"]) == ["Priya"]

    # Subsequent ordinary reruns must NEVER insert a duplicate row
    at.run()
    at.run()
    assert not at.exception
    assert len(history("APP-01", db_path=db_path)) == 1

    # Second explicit submit: decline -> appends row #2 without deleting row #1
    action, staff, reason, note, submit_btn = _decision_widgets(at)
    action.set_value("decline")
    staff.set_value("Rohan")
    reason.set_value("Missing valid induction certificate.")
    note.set_value("Final follow-up")
    submit_btn.click().run()
    assert not at.exception

    rows_after_second = history("APP-01", db_path=db_path)
    assert len(rows_after_second) == 2
    assert [r.action for r in rows_after_second] == ["ask_for_information", "decline"]
    assert rows_after_second[1].id > rows_after_second[0].id
    assert latest("APP-01", db_path=db_path) == rows_after_second[1]

    # Deterministic oldest-to-newest order in both helper table and rendered history table
    history_df = at.dataframe[1].value
    assert list(history_df["ID"]) == [rows_after_second[0].id, rows_after_second[1].id]
    assert list(history_df["Staff Name"]) == ["Priya", "Rohan"]
    assert list(decisions_to_table(rows_after_second)["ID"]) == [
        rows_after_second[0].id,
        rows_after_second[1].id,
    ]
    assert list(at.markdown) == []


def test_fingerprints_deterministic_ignore_pii_and_detect_app_draft_both_and_legacy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fingerprints exclude PII, ignore dict key order, and detect app/draft/both/legacy cleanly."""
    in_dir, out_dir = _write_review_fixture(tmp_path)
    ds_base = load_review_data(in_dir, out_dir)
    detail_base = get_application_detail(ds_base, "APP-01")
    assert detail_base is not None

    # No prior decision -> no changed-since-decision warning
    no_dec_status = compare_decision_fingerprints(None, detail_base)
    assert isinstance(no_dec_status, DecisionChangeStatus)
    assert no_dec_status.has_decision is False
    assert no_dec_status.any_changed is False

    # Identical content with different dict key order in availability/inductions/suggested_areas matches
    in_reordered, out_reordered = _write_review_fixture(tmp_path / "reordered")
    app_lines = (in_reordered / "applications.jsonl").read_text(encoding="utf-8").splitlines()
    app1_obj = json.loads(app_lines[2])
    app1_obj["availability"]["windows"] = [{"to": "20:00", "from": "18:00", "day": "Tue"}]
    # Changing excluded sensitive PII (email, phone, dob, emergency_contact) MUST NOT alter fingerprints
    app1_obj["applicant"]["email"] = "changed-email@example.org"
    app1_obj["applicant"]["phone"] = "+919999999999"
    app1_obj["applicant"]["date_of_birth"] = "1990-01-01"
    app1_obj["emergency_contact"] = {"name": "Other Person", "phone": "+919111111111"}
    app_lines[2] = json.dumps(app1_obj)
    (in_reordered / "applications.jsonl").write_text("\n".join(app_lines) + "\n", encoding="utf-8")

    ds_reordered = load_review_data(in_reordered, out_reordered)
    detail_reordered = get_application_detail(ds_reordered, "APP-01")
    assert detail_reordered is not None
    assert compute_application_fingerprint(detail_reordered) == compute_application_fingerprint(detail_base)
    assert compute_draft_fingerprint(detail_reordered) == compute_draft_fingerprint(detail_base)

    # Record a decision against the baseline in UI
    db_path = tmp_path / "decisions.db"
    at = _open_detail_in_apptest(in_dir, out_dir, db_path, "APP-01", monkeypatch)
    action, staff, _reason, _note, submit_btn = _decision_widgets(at)
    action.set_value("book_induction")
    staff.set_value("Asha")
    submit_btn.click().run()
    saved_initial = latest("APP-01", db_path=db_path)
    assert saved_initial is not None

    # 1. Change application content only (keep draft identical)
    app_only_lines = (in_dir / "applications.jsonl").read_text(encoding="utf-8").splitlines()
    app1_changed = json.loads(app_only_lines[2])
    app1_changed["project_idea"] = "Updated CNC aluminum enclosure project."
    app_only_lines[2] = json.dumps(app1_changed)
    (in_dir / "applications.jsonl").write_text("\n".join(app_only_lines) + "\n", encoding="utf-8")

    at_app_changed = _open_detail_in_apptest(in_dir, out_dir, db_path, "APP-01", monkeypatch)
    assert any(
        "application content has changed" in w.value.lower()
        for w in at_app_changed.warning
    )
    assert not any("both application content" in w.value.lower() for w in at_app_changed.warning)
    # Old decision fingerprints remain unchanged in DB
    assert latest("APP-01", db_path=db_path) == saved_initial

    # 2. Restore application content, change draft content only
    in_fresh, out_draft_changed = _write_review_fixture(tmp_path / "draft_only")
    draft_lines = (out_draft_changed / "drafts.jsonl").read_text(encoding="utf-8").splitlines()
    d1 = json.loads(draft_lines[0])
    d1["summary"] = "Updated model summary after rerun."
    draft_lines[0] = json.dumps(d1)
    (out_draft_changed / "drafts.jsonl").write_text("\n".join(draft_lines) + "\n", encoding="utf-8")

    at_draft_changed = _open_detail_in_apptest(
        in_fresh, out_draft_changed, db_path, "APP-01", monkeypatch
    )
    assert any(
        "generated draft has changed" in w.value.lower()
        for w in at_draft_changed.warning
    )

    # 3. Both application and draft changed -> combined warning
    at_both_changed = _open_detail_in_apptest(
        in_dir, out_draft_changed, db_path, "APP-01", monkeypatch
    )
    assert any(
        "both application content and generated draft" in w.value.lower()
        for w in at_both_changed.warning
    )

    # 4. Legacy empty fingerprints on APP-02 -> handled safely with no bogus changed warning
    legacy_row = add_decision(
        "APP-02",
        "book_induction",
        staff_name="LegacyStaff",
        app_fingerprint="",
        draft_fingerprint="",
        db_path=db_path,
    )
    detail_app2 = get_application_detail(ds_base, "APP-02")
    assert detail_app2 is not None
    legacy_status = compare_decision_fingerprints(legacy_row, detail_app2)
    assert legacy_status.has_decision is True
    assert legacy_status.any_changed is False
    assert legacy_status.has_legacy_missing is True

    at_legacy = _open_detail_in_apptest(in_dir, out_dir, db_path, "APP-02", monkeypatch)
    assert not any("changed since last decision" in w.value.lower() for w in at_legacy.warning)
    assert any("missing legacy fingerprint" in i.value.lower() for i in at_legacy.info)
    assert any("LegacyStaff" in t.value for t in at_legacy.text)


def test_database_errors_do_not_claim_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SQLite failures during save or load surface st.error and never emit st.success."""
    in_dir, out_dir = _write_review_fixture(tmp_path)
    db_path = tmp_path / "decisions.db"

    at = _open_detail_in_apptest(in_dir, out_dir, db_path, "APP-01", monkeypatch)

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise StoreDatabaseError("simulated sqlite disk failure")

    monkeypatch.setattr("brasswork.store.add_decision", _boom)
    action, staff, _reason, _note, submit_btn = _decision_widgets(at)
    action.set_value("book_induction")
    staff.set_value("Asha")
    submit_btn.click().run()
    assert not at.exception
    assert not at.success
    assert any("decision was NOT saved" in err.value for err in at.error)

    # Directory passed as --db path triggers read error cleanly without crashing UI
    bad_db_dir = tmp_path / "db_is_dir"
    bad_db_dir.mkdir()
    at_bad_db = _open_detail_in_apptest(in_dir, out_dir, bad_db_dir, "APP-01", monkeypatch)
    assert not at_bad_db.exception
    assert any("Could not load recorded decisions" in err.value for err in at_bad_db.error)


def test_pipeline_rerun_preserves_decisions_db_and_triggers_change_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rerunning the pipeline leaves decisions.db intact and triggers warning when outputs update."""
    in_dir, out_dir = _write_review_fixture(tmp_path)
    db_path = tmp_path / "var" / "decisions.db"

    # Initial pipeline run + staff decision in UI
    run_pipeline(in_dir, out_dir, offline=True)
    at = _open_detail_in_apptest(in_dir, out_dir, db_path, "APP-01", monkeypatch)
    action, staff, _reason, _note, submit_btn = _decision_widgets(at)
    action.set_value("book_induction")
    staff.set_value("Asha")
    submit_btn.click().run()
    saved_before = latest("APP-01", db_path=db_path)
    assert saved_before is not None

    # Update input application text and rerun offline pipeline twice into same out_dir
    lines = (in_dir / "applications.jsonl").read_text(encoding="utf-8").splitlines()
    app1 = json.loads(lines[2])
    app1["project_idea"] = "Build a welding jig after safety induction."
    lines[2] = json.dumps(app1)
    (in_dir / "applications.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    run_pipeline(in_dir, out_dir, offline=True)
    run_pipeline(in_dir, out_dir, offline=True)

    # Database row must survive completely untouched by pipeline reruns
    assert db_path.is_file()
    assert history("APP-01", db_path=db_path) == [saved_before]

    # Reloading app detects changed application/draft and shows saved decision + warning
    at_reloaded = _open_detail_in_apptest(in_dir, out_dir, db_path, "APP-01", monkeypatch)
    assert any("changed since last decision" in w.value.lower() for w in at_reloaded.warning)
    assert any("Asha" in t.value for t in at_reloaded.text)


def test_app_download_button_exports_all_decisions_from_configured_db_without_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decision History destination displays global Current/Historical status and exports CSV cleanly."""
    in_dir, out_dir = _write_review_fixture(tmp_path)
    db_path = tmp_path / "custom_var" / "decisions.db"

    captured_exports: list[tuple[Path, str]] = []
    real_export_csv = export_csv

    def _spy_export_csv(
        output_path: str | Path | None = None,
        *,
        db_path: str | Path = db_path,
    ) -> str:
        text = real_export_csv(output_path, db_path=db_path)
        captured_exports.append((Path(db_path), text))
        return text

    monkeypatch.setattr("brasswork.store.export_csv", _spy_export_csv)

    # 1. Empty non-existent DB on Decision History -> header-only CSV without creating DB
    monkeypatch.setattr(
        sys,
        "argv",
        ["app.py", "--input", str(in_dir), "--output", str(out_dir), "--db", str(db_path)],
    )
    at = AppTest.from_file(str(REPO_ROOT / "app.py")).run()
    assert not at.exception
    next(b for b in at.button if b.key == "nav_Decision_History").click().run()
    assert not at.exception
    assert not db_path.exists()
    assert len(at.download_button) == 1
    assert at.download_button[0].label == "Export decisions.csv"
    assert at.download_button[0].proto.url.endswith(".csv")
    assert captured_exports and captured_exports[-1][0] == db_path
    empty_rows = list(csv.DictReader(io.StringIO(captured_exports[-1][1])))
    assert empty_rows == []
    assert list(csv.DictReader(io.StringIO(captured_exports[-1][1])).fieldnames or []) == list(
        EXPORT_CSV_HEADER
    )

    at.download_button[0].click().run()
    assert not at.exception
    assert not db_path.exists()

    # 2. Record decisions across APP-01 (two rows) and APP-02 (one row)
    add_decision("APP-01", "ask_for_information", staff_name="Asha", note="First", db_path=db_path)
    add_decision("APP-02", "book_induction", staff_name="Rohan", note="=SUM(1)", db_path=db_path)
    history_before_download = history(db_path=db_path)

    # Open APP-01 in Review, submit second decision, then navigate to Decision History & download CSV
    at_detail = _open_detail_in_apptest(in_dir, out_dir, db_path, "APP-01", monkeypatch)
    action, staff, reason, note, submit_btn = _decision_widgets(at_detail)
    action.set_value("decline")
    staff.set_value("Priya")
    reason.set_value("Missing induction")
    note.set_value("Line 1,\nLine 2")
    submit_btn.click().run()
    assert not at_detail.exception

    next(b for b in at_detail.button if b.key == "nav_Decision_History").click().run()
    assert not at_detail.exception
    assert len(at_detail.dataframe) == 1
    audit_df = at_detail.dataframe[0].value
    assert list(audit_df["Application ID"]) == ["APP-01", "APP-02", "APP-01"]
    assert list(audit_df["Status"]) == ["Historical", "Current", "Current"]
    assert list(all_decisions_to_table(history(db_path=db_path))["Status"]) == [
        "Historical",
        "Current",
        "Current",
    ]

    assert len(at_detail.download_button) == 1
    at_detail.download_button[0].click().run()
    assert not at_detail.exception

    latest_export_db, latest_csv_text = captured_exports[-1]
    assert latest_export_db == db_path
    exported_rows = list(csv.DictReader(io.StringIO(latest_csv_text)))
    assert len(exported_rows) == 3
    assert [(r["application_id"], r["action"], r["is_current"]) for r in exported_rows] == [
        ("APP-01", "ask_for_information", "false"),
        ("APP-02", "book_induction", "true"),
        ("APP-01", "decline", "true"),
    ]
    assert exported_rows[1]["note"] == "'=SUM(1)"
    assert exported_rows[2]["note"] == "Line 1,\nLine 2"

    history_after = history(db_path=db_path)
    assert len(history_after) == len(history_before_download) + 1
    assert list(at_detail.markdown) == []
