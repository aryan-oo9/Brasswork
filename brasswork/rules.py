"""Deterministic eligibility rule checks for Brasswork."""

from collections.abc import Mapping
from datetime import date

from brasswork.models import Application, Area, RuleResult
from brasswork.schedule import MIN_OVERLAP_MINUTES, best_overlap_minutes


def _parse_as_of(as_of: str | date) -> date:
    """Convert an as_of date string or date object into a datetime.date."""
    if isinstance(as_of, date):
        return as_of
    return date.fromisoformat(as_of.strip())


def _parse_iso_date(raw_value: str) -> date | None:
    """Parse an ISO YYYY-MM-DD date string, or return None if blank/invalid."""
    cleaned = raw_value.strip()
    if not cleaned:
        return None
    try:
        return date.fromisoformat(cleaned)
    except ValueError:
        return None


def _age_on_date(dob: date, ref_date: date) -> int:
    """Return full completed years (full birthdays reached) on ref_date."""
    return ref_date.year - dob.year - (
        (ref_date.month, ref_date.day) < (dob.month, dob.day)
    )


def _guardian_name(app: Application) -> str:
    """Extract a non-blank guardian name from app.guardian, or return ''."""
    if not isinstance(app.guardian, dict):
        return ""
    name = app.guardian.get("name")
    if not isinstance(name, str):
        return ""
    return name.strip()


def check_area_open(
    app: Application,
    area_id: str,
    areas: Mapping[str, Area],
) -> RuleResult:
    """Check whether the requested area exists and has status 'open'."""
    area = areas.get(area_id)
    if area is None:
        return RuleResult(
            application_id=app.application_id,
            area_id=area_id,
            check="area_open",
            result="fail",
            detail=f"unknown area '{area_id}'",
        )
    if area.status != "open":
        detail = f"area status is '{area.status}'"
        if area.closed_until:
            detail += f" until {area.closed_until}"
        return RuleResult(
            application_id=app.application_id,
            area_id=area_id,
            check="area_open",
            result="fail",
            detail=detail,
        )
    return RuleResult(
        application_id=app.application_id,
        area_id=area_id,
        check="area_open",
        result="pass",
        detail=f"{area.name} is open",
    )


def check_age(
    app: Application,
    area: Area,
    as_of: str | date,
) -> RuleResult:
    """Check minimum age and guardian requirement on as_of using DOB only."""
    ref_date = _parse_as_of(as_of)
    dob = _parse_iso_date(app.date_of_birth)

    if dob is None:
        return RuleResult(
            application_id=app.application_id,
            area_id=area.area_id,
            check="age",
            result="unclear",
            detail="date of birth is missing or invalid",
        )

    if dob > ref_date:
        return RuleResult(
            application_id=app.application_id,
            area_id=area.area_id,
            check="age",
            result="unclear",
            detail=f"date of birth {dob.isoformat()} is after {ref_date.isoformat()}",
        )

    age = _age_on_date(dob, ref_date)
    mismatch_note = ""
    if app.stated_age is not None and app.stated_age != age:
        mismatch_note = f"; stated_age {app.stated_age} disagrees with DOB"

    if age < area.min_age:
        return RuleResult(
            application_id=app.application_id,
            area_id=area.area_id,
            check="age",
            result="fail",
            detail=f"age {age} is below minimum {area.min_age}{mismatch_note}",
        )

    guardian = _guardian_name(app)
    if age < area.guardian_below and not guardian:
        return RuleResult(
            application_id=app.application_id,
            area_id=area.area_id,
            check="age",
            result="fail",
            detail=(
                f"age {age} is below {area.guardian_below} and no guardian is named"
                f"{mismatch_note}"
            ),
        )

    if age < area.guardian_below:
        detail = (
            f"age {age} meets minimum {area.min_age} with guardian named"
            f"{mismatch_note}"
        )
    else:
        detail = f"age {age} meets minimum {area.min_age}{mismatch_note}"

    return RuleResult(
        application_id=app.application_id,
        area_id=area.area_id,
        check="age",
        result="pass",
        detail=detail,
    )


def _add_twelve_months(completed: date) -> date:
    """Add 12 calendar months, mapping 29 February to 28 February."""
    try:
        return completed.replace(year=completed.year + 1)
    except ValueError:
        return date(completed.year + 1, 2, 28)


def check_induction(
    app: Application,
    area: Area,
    as_of: str | date,
) -> RuleResult:
    """Check whether a valid matching induction is on record on as_of."""
    ref_date = _parse_as_of(as_of)
    matching = [
        entry
        for entry in app.inductions
        if entry.get("induction") == area.induction
    ]
    if not matching:
        return RuleResult(
            application_id=app.application_id,
            area_id=area.area_id,
            check="induction",
            result="fail",
            detail=f"no {area.induction} induction on record",
        )

    valid_dates: list[date] = []
    expired_dates: list[date] = []
    has_unreadable = False
    has_future = False

    for entry in matching:
        completed = _parse_iso_date(entry.get("completed_on", ""))
        if completed is None:
            has_unreadable = True
            continue
        if completed > ref_date:
            has_future = True
            continue
        expiry = _add_twelve_months(completed)
        if ref_date < expiry:
            valid_dates.append(completed)
        else:
            expired_dates.append(completed)

    if valid_dates:
        latest_valid = max(valid_dates)
        return RuleResult(
            application_id=app.application_id,
            area_id=area.area_id,
            check="induction",
            result="pass",
            detail=f"{area.induction} completed on {latest_valid.isoformat()}",
        )

    if expired_dates:
        latest_expired = max(expired_dates)
        return RuleResult(
            application_id=app.application_id,
            area_id=area.area_id,
            check="induction",
            result="fail",
            detail=(
                f"{area.induction} completed on {latest_expired.isoformat()} is expired"
            ),
        )

    reasons: list[str] = []
    if has_future:
        reasons.append("future completion date")
    if has_unreadable:
        reasons.append("unreadable completion date")
    return RuleResult(
        application_id=app.application_id,
        area_id=area.area_id,
        check="induction",
        result="unclear",
        detail=f"{area.induction} has {' and '.join(reasons)}",
    )


def check_availability(
    app: Application,
    area: Area,
    as_of: str | date,
    slot_timezone: str,
) -> RuleResult:
    """Check whether any single availability window overlaps an open slot by >= 60 min."""
    best_minutes, detail = best_overlap_minutes(app, area, slot_timezone, as_of)
    if best_minutes is None:
        result = "unclear"
    elif best_minutes >= MIN_OVERLAP_MINUTES:
        result = "pass"
    else:
        result = "fail"

    return RuleResult(
        application_id=app.application_id,
        area_id=area.area_id,
        check="availability",
        result=result,
        detail=detail,
    )


def check_application(
    app: Application,
    areas: Mapping[str, Area],
    as_of: str | date,
    slot_timezone: str,
) -> list[RuleResult]:
    """Run all deterministic eligibility checks for each distinct requested area."""
    results: list[RuleResult] = []
    for area_id in dict.fromkeys(app.requested_areas):
        open_result = check_area_open(app, area_id, areas)
        results.append(open_result)
        if open_result.result != "pass":
            continue
        area = areas[area_id]
        results.append(check_age(app, area, as_of))
        results.append(check_induction(app, area, as_of))
        results.append(check_availability(app, area, as_of, slot_timezone))
    return results
