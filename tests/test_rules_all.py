"""Tests for U3.4 check_application orchestration and full rule_checks output."""

from collections import Counter
import csv
from pathlib import Path

from brasswork.identity import resolve
from brasswork.ingest import load_areas, read_applications
from brasswork.models import CHECKS, RESULTS, Application, Area
from brasswork.rules import check_application
from brasswork.writers import write_rule_checks

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _make_areas() -> dict[str, Area]:
    """Build synthetic areas without hardcoding real dataset IDs."""
    return {
        "CRAFT": Area(
            area_id="CRAFT",
            name="Craft Room",
            min_age=14,
            guardian_below=18,
            induction="IND-CRAFT",
            open_slots=[("Mon", "17:00", "20:00")],
            status="open",
        ),
        "KILN": Area(
            area_id="KILN",
            name="Kiln Room",
            min_age=18,
            guardian_below=18,
            induction="IND-KILN",
            open_slots=[("Sat", "10:00", "14:00")],
            status="closed",
            closed_until="2027-01-15",
        ),
        "SEW": Area(
            area_id="SEW",
            name="Sewing Corner",
            min_age=12,
            guardian_below=16,
            induction="IND-SEW",
            open_slots=[("Wed", "18:00", "21:00")],
            status="open",
        ),
    }


def test_check_application_multi_area_order_and_deduplication() -> None:
    """Distinct areas run in fixed check order; repeated area IDs are deduplicated."""
    areas = _make_areas()
    app = Application(
        application_id="APP-100",
        applicant_name="Neha",
        date_of_birth="2000-01-01",
        requested_areas=["CRAFT", "SEW", "CRAFT"],
        availability_timezone="Asia/Kolkata",
        availability_windows=[{"day": "Mon", "from": "17:00", "to": "19:00"}],
        inductions=[{"induction": "IND-CRAFT", "completed_on": "2026-06-01"}],
    )

    results = check_application(app, areas, "2026-12-01", "Asia/Kolkata")

    assert len(results) == 8
    assert [(r.area_id, r.check) for r in results] == [
        ("CRAFT", "area_open"),
        ("CRAFT", "age"),
        ("CRAFT", "induction"),
        ("CRAFT", "availability"),
        ("SEW", "area_open"),
        ("SEW", "age"),
        ("SEW", "induction"),
        ("SEW", "availability"),
    ]
    assert [r.result for r in results[:4]] == ["pass", "pass", "pass", "pass"]
    assert [r.result for r in results[4:]] == ["pass", "pass", "fail", "fail"]
    assert all(r.result in RESULTS for r in results)


def test_check_application_closed_and_unknown_early_exit_with_open_mix() -> None:
    """Closed and unknown areas emit area_open fail only; open areas still run."""
    areas = _make_areas()
    app = Application(
        application_id="APP-200",
        applicant_name="Tariq",
        date_of_birth="1995-05-05",
        requested_areas=["KILN", "ROBOTICS", "CRAFT"],
        availability_timezone="Asia/Kolkata",
        availability_windows=[{"day": "Mon", "from": "17:00", "to": "19:00"}],
        inductions=[],
    )

    results = check_application(app, areas, "2026-12-01", "Asia/Kolkata")

    assert [(r.area_id, r.check, r.result) for r in results] == [
        ("KILN", "area_open", "fail"),
        ("ROBOTICS", "area_open", "fail"),
        ("CRAFT", "area_open", "pass"),
        ("CRAFT", "age", "pass"),
        ("CRAFT", "induction", "fail"),
        ("CRAFT", "availability", "pass"),
    ]


def test_check_application_real_dataset_and_rule_checks_csv(tmp_path: Path) -> None:
    """Verify full real dataset counts (962 rows) and CSV round-trip."""
    areas, as_of, slot_tz = load_areas(DATA_DIR / "areas.json")
    apps, _ = read_applications(DATA_DIR / "applications.jsonl")
    current, _, _ = resolve(apps)

    all_results = []
    for app in current:
        all_results.extend(check_application(app, areas, as_of, slot_tz))

    counts = Counter((r.check, r.result) for r in all_results)
    assert len(all_results) == 962
    assert counts[("area_open", "pass")] == 240
    assert counts[("area_open", "fail")] == 2
    assert counts[("area_open", "unclear")] == 0
    assert counts[("age", "pass")] == 237
    assert counts[("age", "fail")] == 3
    assert counts[("age", "unclear")] == 0
    assert counts[("induction", "pass")] == 62
    assert counts[("induction", "fail")] == 178
    assert counts[("induction", "unclear")] == 0
    assert counts[("availability", "pass")] == 236
    assert counts[("availability", "fail")] == 2
    assert counts[("availability", "unclear")] == 2

    out_csv = write_rule_checks(tmp_path / "rule_checks.csv", all_results)
    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = list(reader)

    assert header == ["application_id", "area_id", "check", "result", "detail"]
    assert len(rows) == 962
    assert all(row[2] in CHECKS and row[3] in RESULTS for row in rows)
