"""Tests for U3.1 area_open and age rules in brasswork.rules."""

from pathlib import Path

from brasswork.identity import resolve
from brasswork.ingest import load_areas, read_applications
from brasswork.models import Application, Area, RuleResult
from brasswork.rules import check_age, check_area_open

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _make_area(
    area_id: str = "WOOD",
    *,
    name: str = "Woodshop",
    min_age: int = 16,
    guardian_below: int = 18,
    status: str = "open",
    closed_until: str | None = None,
) -> Area:
    """Create a synthetic Area for rule unit tests."""
    return Area(
        area_id=area_id,
        name=name,
        min_age=min_age,
        guardian_below=guardian_below,
        induction=f"IND-{area_id}",
        status=status,
        closed_until=closed_until,
    )


def _make_app(
    app_id: str = "APP-1",
    *,
    dob: str = "2000-01-01",
    stated_age: int | None = None,
    guardian: dict[str, str] | None = None,
    requested_areas: list[str] | None = None,
) -> Application:
    """Create a synthetic Application for rule unit tests."""
    return Application(
        application_id=app_id,
        applicant_name="Test Applicant",
        date_of_birth=dob,
        stated_age=stated_age,
        guardian=guardian,
        requested_areas=requested_areas or ["WOOD"],
    )


def test_check_area_open_pass_unknown_and_closed() -> None:
    """Open area passes; unknown and non-open areas fail."""
    areas = {
        "WOOD": _make_area("WOOD", name="Woodshop", status="open"),
        "LASER": _make_area(
            "LASER", name="Laser cutter", status="closed", closed_until="2027-02-15"
        ),
        "PAINT": _make_area("PAINT", name="Paint booth", status="paused"),
    }
    app = _make_app()

    res_open = check_area_open(app, "WOOD", areas)
    assert res_open == RuleResult(
        application_id="APP-1",
        area_id="WOOD",
        check="area_open",
        result="pass",
        detail="Woodshop is open",
    )

    res_unknown = check_area_open(app, "ROBOTICS", areas)
    assert res_unknown.check == "area_open"
    assert res_unknown.result == "fail"
    assert "unknown" in res_unknown.detail.lower()

    res_closed = check_area_open(app, "LASER", areas)
    assert res_closed.result == "fail"
    assert "closed" in res_closed.detail.lower()
    assert "2027-02-15" in res_closed.detail

    res_paused = check_area_open(app, "PAINT", areas)
    assert res_paused.result == "fail"
    assert "paused" in res_paused.detail.lower()


def test_check_age_birthday_boundaries_and_leap_day() -> None:
    """Birthday on as_of passes; day after fails; leap-day DOB handled safely."""
    wood = _make_area("WOOD", min_age=16, guardian_below=16)

    on_birthday = _make_app("APP-ON", dob="2010-12-01")
    day_after = _make_app("APP-AFTER", dob="2010-12-02")

    res_on = check_age(on_birthday, wood, "2026-12-01")
    assert res_on.result == "pass"
    assert "16" in res_on.detail

    res_after = check_age(day_after, wood, "2026-12-01")
    assert res_after.result == "fail"
    assert "15" in res_after.detail

    leap_app = _make_app("APP-LEAP", dob="2008-02-29")
    assert check_age(leap_app, wood, "2024-02-28").result == "fail"
    assert check_age(leap_app, wood, "2024-02-29").result == "pass"
    # On 2025-02-28 (non-leap year), someone born 2008-02-29 is still 16 (min 16)
    elec17 = _make_area("ELEC", min_age=17, guardian_below=17)
    assert check_age(leap_app, elec17, "2025-02-28").result == "fail"
    assert check_age(leap_app, elec17, "2025-03-01").result == "pass"


def test_check_age_below_min_even_with_guardian_fails() -> None:
    """Applicant below min_age fails even when a guardian is named."""
    wood = _make_area("WOOD", min_age=16, guardian_below=18)
    app = _make_app(dob="2012-05-25", guardian={"name": "Parent Name"})

    res = check_age(app, wood, "2026-12-01")
    assert res.result == "fail"
    assert "14" in res.detail
    assert "16" in res.detail


def test_check_age_guardian_threshold_cases() -> None:
    """Guardian rule checks non-blank name only when age < guardian_below."""
    wood = _make_area("WOOD", min_age=16, guardian_below=18)

    no_guardian = _make_app("APP-1", dob="2009-11-05", guardian=None)
    res_no = check_age(no_guardian, wood, "2026-12-01")
    assert res_no.result == "fail"
    assert "guardian" in res_no.detail.lower()

    blank_guardian = _make_app("APP-2", dob="2009-11-05", guardian={"name": "   "})
    res_blank = check_age(blank_guardian, wood, "2026-12-01")
    assert res_blank.result == "fail"
    assert "guardian" in res_blank.detail.lower()

    named_guardian = _make_app(
        "APP-3", dob="2009-11-05", guardian={"name": "Nikhil Haddad"}
    )
    res_named = check_age(named_guardian, wood, "2026-12-01")
    assert res_named.result == "pass"
    assert "guardian" in res_named.detail.lower()

    at_threshold = _make_app("APP-4", dob="2008-12-01", guardian=None)
    res_at = check_age(at_threshold, wood, "2026-12-01")
    assert res_at.result == "pass"
    assert "18" in res_at.detail


def test_check_age_missing_invalid_and_future_dob_return_unclear() -> None:
    """Missing, unparsable, or future DOBs return unclear."""
    wood = _make_area("WOOD", min_age=16, guardian_below=18)

    for bad_dob in ("", "   ", "01-12-2000", "2026-02-30"):
        res = check_age(_make_app(dob=bad_dob), wood, "2026-12-01")
        assert res.result == "unclear"

    future = _make_app(dob="2026-12-02")
    res_future = check_age(future, wood, "2026-12-01")
    assert res_future.result == "unclear"
    assert "2026-12-02" in res_future.detail


def test_check_age_stated_age_mismatch_does_not_override_dob() -> None:
    """stated_age mismatch is noted in detail without overriding DOB eligibility."""
    elec = _make_area("ELEC", name="Electronics bench", min_age=12, guardian_below=16)
    app = _make_app("APP-45073", dob="2011-04-07", stated_age=19, guardian=None)

    res = check_age(app, elec, "2026-12-01")
    assert res.result == "fail"
    assert "15" in res.detail
    assert "stated_age 19" in res.detail


def test_real_dataset_u3_1_expectations() -> None:
    """Verify ROBOTICS/LASER fail area_open only and lines 7, 153, 180 fail age."""
    areas, as_of, _ = load_areas(DATA_DIR / "areas.json")
    apps, _ = read_applications(DATA_DIR / "applications.jsonl")
    current, _, _ = resolve(apps)

    area_open_results: list[RuleResult] = []
    age_results: list[RuleResult] = []
    line_by_app = {app.application_id: app.line_number for app in current}

    for app in current:
        for area_id in dict.fromkeys(app.requested_areas):
            open_res = check_area_open(app, area_id, areas)
            area_open_results.append(open_res)
            if open_res.result != "pass":
                continue
            age_results.append(check_age(app, areas[area_id], as_of))

    open_fails = [(r.application_id, r.area_id) for r in area_open_results if r.result == "fail"]
    assert sorted(open_fails) == [
        ("APP-33641", "ROBOTICS"),
        ("APP-89616", "LASER"),
    ]
    assert not any(
        r.area_id in {"ROBOTICS", "LASER"} for r in age_results
    )

    age_fails = sorted(
        line_by_app[r.application_id] for r in age_results if r.result == "fail"
    )
    assert age_fails == [7, 153, 180]
    assert all(r.result != "unclear" for r in age_results)
