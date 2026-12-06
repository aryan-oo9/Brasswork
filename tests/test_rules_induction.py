"""Tests for U3.2 induction eligibility checks in brasswork.rules."""

from pathlib import Path

from brasswork.identity import resolve
from brasswork.ingest import load_areas, read_applications
from brasswork.models import Application, Area, RuleResult
from brasswork.rules import check_area_open, check_induction

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _make_area(area_id: str = "ELEC", induction: str = "IND-ELEC") -> Area:
    """Create a synthetic open Area for induction unit tests."""
    return Area(
        area_id=area_id,
        name="Electronics bench",
        min_age=12,
        guardian_below=16,
        induction=induction,
        status="open",
    )


def _make_app(
    app_id: str = "APP-1",
    *,
    inductions: list[dict[str, str]] | None = None,
    requested_areas: list[str] | None = None,
) -> Application:
    """Create a synthetic Application with induction records."""
    return Application(
        application_id=app_id,
        applicant_name="Test Applicant",
        requested_areas=requested_areas or ["ELEC"],
        inductions=inductions if inductions is not None else [],
    )


def test_check_induction_valid_within_twelve_months() -> None:
    """Valid matching induction strictly before its 12-month expiry passes."""
    area = _make_area("ELEC", "IND-ELEC")
    app = _make_app(
        inductions=[{"induction": "IND-ELEC", "completed_on": "2025-12-02"}]
    )

    res = check_induction(app, area, "2026-12-01")

    assert res == RuleResult(
        application_id="APP-1",
        area_id="ELEC",
        check="induction",
        result="pass",
        detail="IND-ELEC completed on 2025-12-02",
    )


def test_check_induction_anniversary_date_is_expired() -> None:
    """Exactly 12 calendar months ago (anniversary day) is expired."""
    area = _make_area("ELEC", "IND-ELEC")
    app = _make_app(
        inductions=[{"induction": "IND-ELEC", "completed_on": "2025-12-01"}]
    )

    res = check_induction(app, area, "2026-12-01")

    assert res.check == "induction"
    assert res.result == "fail"
    assert "expired" in res.detail.lower()


def test_check_induction_calendar_months_vs_365_days_and_leap_day() -> None:
    """29 Feb + 12 months expires on 28 Feb next year (calendar months, not 365 days)."""
    area = _make_area("ELEC", "IND-ELEC")
    leap_app = _make_app(
        inductions=[{"induction": "IND-ELEC", "completed_on": "2024-02-29"}]
    )

    # 2025-02-27 is strictly before 2025-02-28 -> pass
    assert check_induction(leap_app, area, "2025-02-27").result == "pass"
    # 2025-02-28 is the 12-month expiry date (29 Feb -> 28 Feb) -> expired
    assert check_induction(leap_app, area, "2025-02-28").result == "fail"

    # Non-leap into leap year: 2023-03-01 -> 2024-03-01 (366 days, not 365)
    leap_span_app = _make_app(
        inductions=[{"induction": "IND-ELEC", "completed_on": "2023-03-01"}]
    )
    assert check_induction(leap_span_app, area, "2024-02-29").result == "pass"
    assert check_induction(leap_span_app, area, "2024-03-01").result == "fail"


def test_check_induction_no_matching_code_fails() -> None:
    """Empty inductions or only different area codes fail."""
    area = _make_area("ELEC", "IND-ELEC")

    assert check_induction(_make_app(inductions=[]), area, "2026-12-01").result == "fail"
    wrong_code = _make_app(
        inductions=[{"induction": "IND-WOOD", "completed_on": "2026-10-01"}]
    )
    res = check_induction(wrong_code, area, "2026-12-01")
    assert res.result == "fail"
    assert "IND-ELEC" in res.detail


def test_check_induction_one_expired_plus_one_valid_passes() -> None:
    """Any valid matching induction passes even if an older or bad entry exists."""
    area = _make_area("ELEC", "IND-ELEC")
    app = _make_app(
        inductions=[
            {"induction": "IND-ELEC", "completed_on": "2024-01-10"},
            {"induction": "IND-ELEC", "completed_on": "not-a-date"},
            {"induction": "IND-ELEC", "completed_on": "2026-05-01"},
        ]
    )

    res = check_induction(app, area, "2026-12-01")
    assert res.result == "pass"
    assert "2026-05-01" in res.detail


def test_check_induction_unreadable_future_and_mixed_precedence() -> None:
    """Only unreadable/future matching entries -> unclear; mixed expired+future -> fail."""
    area = _make_area("ELEC", "IND-ELEC")

    bad_date = _make_app(
        inductions=[{"induction": "IND-ELEC", "completed_on": "2026-99-99"}]
    )
    res_bad = check_induction(bad_date, area, "2026-12-01")
    assert res_bad.result == "unclear"

    future_date = _make_app(
        inductions=[{"induction": "IND-ELEC", "completed_on": "2026-12-02"}]
    )
    res_future = check_induction(future_date, area, "2026-12-01")
    assert res_future.result == "unclear"
    assert "future" in res_future.detail.lower()

    same_day = _make_app(
        inductions=[{"induction": "IND-ELEC", "completed_on": "2026-12-01"}]
    )
    assert check_induction(same_day, area, "2026-12-01").result == "pass"

    mixed_expired_and_future = _make_app(
        inductions=[
            {"induction": "IND-ELEC", "completed_on": "2024-01-01"},
            {"induction": "IND-ELEC", "completed_on": "2027-01-01"},
        ]
    )
    assert (
        check_induction(mixed_expired_and_future, area, "2026-12-01").result == "fail"
    )


def test_real_dataset_u3_2_expectations() -> None:
    """Line 61 fails, line 66 passes, and total passes over current apps is 62."""
    areas, as_of, _ = load_areas(DATA_DIR / "areas.json")
    apps, _ = read_applications(DATA_DIR / "applications.jsonl")
    current, _, _ = resolve(apps)

    results_by_line: dict[int, list[RuleResult]] = {}
    all_induction_results: list[RuleResult] = []

    for app in current:
        for area_id in dict.fromkeys(app.requested_areas):
            open_res = check_area_open(app, area_id, areas)
            if open_res.result != "pass":
                continue
            ind_res = check_induction(app, areas[area_id], as_of)
            all_induction_results.append(ind_res)
            results_by_line.setdefault(app.line_number, []).append(ind_res)

    assert len(all_induction_results) == 240
    assert results_by_line[61][0].result == "fail"
    assert results_by_line[66][0].result == "pass"
    assert sum(1 for r in all_induction_results if r.result == "pass") == 62
    assert sum(1 for r in all_induction_results if r.result == "fail") == 178
    assert sum(1 for r in all_induction_results if r.result == "unclear") == 0
