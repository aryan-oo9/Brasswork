"""Tests for U3.3 availability, time zone conversion, and schedule overlap."""

from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

from brasswork.identity import resolve
from brasswork.ingest import load_areas, read_applications
from brasswork.models import Application, Area, RuleResult
from brasswork.rules import check_area_open, check_availability
from brasswork.schedule import best_overlap_minutes, reference_monday, to_intervals

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _make_area(
    area_id: str = "ELEC",
    open_slots: list[tuple[str, str, str]] | None = None,
) -> Area:
    """Create a synthetic open Area with weekly slots."""
    return Area(
        area_id=area_id,
        name="Electronics bench",
        min_age=12,
        guardian_below=16,
        induction="IND-ELEC",
        open_slots=open_slots
        if open_slots is not None
        else [("Mon", "17:00", "20:00")],
        status="open",
    )


def _make_app(
    app_id: str = "APP-1",
    *,
    tz: str | None = "Asia/Kolkata",
    windows: list[dict[str, str]] | None = None,
) -> Application:
    """Create a synthetic Application with availability data."""
    return Application(
        application_id=app_id,
        applicant_name="Test Applicant",
        requested_areas=["ELEC"],
        availability_timezone=tz,
        availability_windows=windows if windows is not None else [],
    )


def test_reference_monday_calculation() -> None:
    """reference_monday finds the Monday on or after as_of."""
    assert reference_monday("2026-12-01") == date(2026, 12, 7)  # Tuesday -> next Mon
    assert reference_monday("2026-12-07") == date(2026, 12, 7)  # Monday -> same day
    assert reference_monday("2026-12-06") == date(2026, 12, 7)  # Sunday -> next day


def test_overlap_59_60_over_60_and_two_30_min_pieces() -> None:
    """59 min fails; exact 60 and >60 pass; two separate 30-min pieces do not add."""
    area = _make_area(open_slots=[("Mon", "17:00", "20:00")])

    app_59 = _make_app(windows=[{"day": "Mon", "from": "16:00", "to": "17:59"}])
    res_59 = check_availability(app_59, area, "2026-12-01", "Asia/Kolkata")
    assert res_59.result == "fail"
    assert "59" in res_59.detail

    app_60 = _make_app(windows=[{"day": "Mon", "from": "16:00", "to": "18:00"}])
    res_60 = check_availability(app_60, area, "2026-12-01", "Asia/Kolkata")
    assert res_60 == RuleResult(
        application_id="APP-1",
        area_id="ELEC",
        check="availability",
        result="pass",
        detail="best single-slot overlap is 60 minutes",
    )

    app_90 = _make_app(windows=[{"day": "Mon", "from": "18:30", "to": "20:30"}])
    assert check_availability(app_90, area, "2026-12-01", "Asia/Kolkata").result == "pass"

    two_30s = _make_app(
        windows=[
            {"day": "Mon", "from": "16:00", "to": "17:30"},  # 30 min overlap
            {"day": "Mon", "from": "19:30", "to": "21:00"},  # 30 min overlap
        ]
    )
    res_two = check_availability(two_30s, area, "2026-12-01", "Asia/Kolkata")
    assert res_two.result == "fail"
    assert "30" in res_two.detail


def test_timezone_conversion_and_week_boundary_wraps() -> None:
    """Cross-timezone and Sun/Mon week wraps work via -7/0/+7 shifts."""
    # London Sun 20:00-23:00 GMT == IST Mon 01:30-04:30 (next week Mon relative to ref week)
    ist_early_mon = _make_area(open_slots=[("Mon", "01:00", "03:00")])
    london_sun_night = _make_app(
        tz="Europe/London",
        windows=[{"day": "Sun", "from": "20:00", "to": "23:00"}],
    )
    res_london_mon = check_availability(
        london_sun_night, ist_early_mon, "2026-12-01", "Asia/Kolkata"
    )
    assert res_london_mon.result == "pass"
    assert "90" in res_london_mon.detail

    # Singapore Mon 00:00-02:00 SGT == IST Sun 21:30-23:30 (prev week Sun relative to ref week)
    ist_sun_late = _make_area(open_slots=[("Sun", "21:00", "23:00")])
    sg_mon_early = _make_app(
        tz="Asia/Singapore",
        windows=[{"day": "Mon", "from": "00:00", "to": "02:00"}],
    )
    res_sg_sun = check_availability(
        sg_mon_early, ist_sun_late, "2026-12-01", "Asia/Kolkata"
    )
    assert res_sg_sun.result == "pass"
    assert "90" in res_sg_sun.detail


def test_overnight_midnight_00_00_and_24_00_and_equal_times() -> None:
    """00:00, 24:00, and to < from span to next day; to == from is invalid."""
    ist = ZoneInfo("Asia/Kolkata")
    ref_mon = date(2026, 12, 7)

    win_00 = to_intervals("Wed", "21:00", "00:00", ist, ref_mon)
    win_24 = to_intervals("Wed", "21:00", "24:00", ist, ref_mon)
    assert win_00 == win_24
    assert len(win_00) == 1
    assert (win_00[0][1] - win_00[0][0]).total_seconds() == 3 * 3600

    overnight = to_intervals("Sat", "22:00", "01:30", ist, ref_mon)
    assert len(overnight) == 1
    assert overnight[0][1].day == overnight[0][0].day + 1
    assert (overnight[0][1] - overnight[0][0]).total_seconds() == 3.5 * 3600

    assert to_intervals("Mon", "10:00", "10:00", ist, ref_mon) == []
    assert to_intervals("Mon", "00:00", "00:00", ist, ref_mon) == []


def test_dst_sensitive_conversion_uses_reference_date() -> None:
    """London 12:00-13:00 matches IST 17:30-18:30 in Dec (GMT) but misses in Jul (BST)."""
    area = _make_area(open_slots=[("Mon", "17:30", "18:30")])
    london_app = _make_app(
        tz="Europe/London",
        windows=[{"day": "Mon", "from": "12:00", "to": "13:00"}],
    )

    winter_res = check_availability(london_app, area, "2026-12-01", "Asia/Kolkata")
    assert winter_res.result == "pass"
    assert "60" in winter_res.detail

    summer_res = check_availability(london_app, area, "2026-07-01", "Asia/Kolkata")
    assert summer_res.result == "fail"
    assert "0" in summer_res.detail


def test_unclear_on_missing_unknown_tz_or_unusable_windows_or_slots() -> None:
    """Missing/unknown timezone, malformed windows, or unusable area slots -> unclear."""
    valid_area = _make_area(open_slots=[("Mon", "17:00", "20:00")])

    assert (
        check_availability(
            _make_app(tz=None, windows=[{"day": "Mon", "from": "17:00", "to": "19:00"}]),
            valid_area,
            "2026-12-01",
            "Asia/Kolkata",
        ).result
        == "unclear"
    )
    assert (
        check_availability(
            _make_app(
                tz="Mars/Base", windows=[{"day": "Mon", "from": "17:00", "to": "19:00"}]
            ),
            valid_area,
            "2026-12-01",
            "Asia/Kolkata",
        ).result
        == "unclear"
    )
    assert (
        check_availability(
            _make_app(tz="Asia/Kolkata", windows=[]),
            valid_area,
            "2026-12-01",
            "Asia/Kolkata",
        ).result
        == "unclear"
    )

    malformed_windows_app = _make_app(
        tz="Asia/Kolkata",
        windows=[
            {"day": "Funday", "from": "10:00", "to": "12:00"},
            {"day": "Mon", "from": "25:00", "to": "26:00"},
            {"day": "Mon", "from": "10:60", "to": "12:00"},
            {"day": "Mon", "from": "10am", "to": "12pm"},
            {"day": "Mon", "from": "10:00", "to": "10:00"},
        ],
    )
    assert (
        check_availability(
            malformed_windows_app, valid_area, "2026-12-01", "Asia/Kolkata"
        ).result
        == "unclear"
    )

    empty_slots_area = _make_area(open_slots=[])
    assert (
        check_availability(
            _make_app(windows=[{"day": "Mon", "from": "17:00", "to": "19:00"}]),
            empty_slots_area,
            "2026-12-01",
            "Asia/Kolkata",
        ).result
        == "unclear"
    )

    all_bad_slots_area = _make_area(open_slots=[("Mon", "99:00", "10:00")])
    assert (
        check_availability(
            _make_app(windows=[{"day": "Mon", "from": "17:00", "to": "19:00"}]),
            all_bad_slots_area,
            "2026-12-01",
            "Asia/Kolkata",
        ).result
        == "unclear"
    )

    # One malformed workshop slot is skipped when another valid slot remains
    mixed_slots_area = _make_area(
        open_slots=[("Funday", "10:00", "12:00"), ("Mon", "17:00", "20:00")]
    )
    assert (
        check_availability(
            _make_app(windows=[{"day": "Mon", "from": "17:00", "to": "19:00"}]),
            mixed_slots_area,
            "2026-12-01",
            "Asia/Kolkata",
        ).result
        == "pass"
    )


def test_real_dataset_u3_3_expectations() -> None:
    """Verify lines 44/80 unclear, 110/187 fail, 169 pass, and 236/2/2 totals."""
    areas, as_of, slot_tz = load_areas(DATA_DIR / "areas.json")
    apps, _ = read_applications(DATA_DIR / "applications.jsonl")
    current, _, _ = resolve(apps)

    results_by_line: dict[int, list[RuleResult]] = {}
    overlaps_by_line: dict[int, list[int | None]] = {}
    all_avail: list[RuleResult] = []
    exact_60_passes = 0

    for app in current:
        for area_id in dict.fromkeys(app.requested_areas):
            if check_area_open(app, area_id, areas).result != "pass":
                continue
            area = areas[area_id]
            res = check_availability(app, area, as_of, slot_tz)
            minutes, _ = best_overlap_minutes(app, area, slot_tz, as_of)
            if minutes == 60 and res.result == "pass":
                exact_60_passes += 1
            all_avail.append(res)
            results_by_line.setdefault(app.line_number, []).append(res)
            overlaps_by_line.setdefault(app.line_number, []).append(minutes)

    assert len(all_avail) == 240
    assert results_by_line[44][0].result == "unclear"
    assert results_by_line[80][0].result == "unclear"
    assert results_by_line[110][0].result == "fail"
    assert results_by_line[187][0].result == "fail"
    assert results_by_line[169][0].result == "pass"
    assert overlaps_by_line[169][0] == 150
    assert exact_60_passes == 11

    assert sum(1 for r in all_avail if r.result == "pass") == 236
    assert sum(1 for r in all_avail if r.result == "fail") == 2
    assert sum(1 for r in all_avail if r.result == "unclear") == 2
