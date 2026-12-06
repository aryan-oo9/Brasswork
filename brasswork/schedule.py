"""Time zone conversion and weekly overlap calculations for Brasswork."""

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from brasswork.models import Application, Area

MIN_OVERLAP_MINUTES: int = 60
WEEK_SHIFTS: tuple[int, ...] = (-7, 0, 7)

_WEEKDAYS: dict[str, int] = {
    "mon": 0,
    "tue": 1,
    "wed": 2,
    "thu": 3,
    "fri": 4,
    "sat": 5,
    "sun": 6,
}


def reference_monday(as_of: str | date) -> date:
    """Return the Monday on or after the as_of date."""
    ref_date = (
        as_of if isinstance(as_of, date) else date.fromisoformat(as_of.strip())
    )
    days_until_monday = (0 - ref_date.weekday()) % 7
    return ref_date + timedelta(days=days_until_monday)


def _resolve_zone(tz_name: str | None) -> ZoneInfo | None:
    """Resolve an IANA time zone name to ZoneInfo, or return None if invalid."""
    if not isinstance(tz_name, str) or not tz_name.strip():
        return None
    try:
        return ZoneInfo(tz_name.strip())
    except (ZoneInfoNotFoundError, ValueError):
        return None


def _parse_hhmm(raw_value: str, *, allow_24: bool) -> tuple[time, bool] | None:
    """Parse HH:MM time text, returning (time_obj, is_24_hour_end) or None."""
    if not isinstance(raw_value, str):
        return None
    cleaned = raw_value.strip()
    parts = cleaned.split(":")
    if len(parts) != 2:
        return None
    hour_str, minute_str = parts
    if (
        not hour_str.isascii()
        or not minute_str.isascii()
        or not hour_str.isdigit()
        or not minute_str.isdigit()
        or len(minute_str) != 2
        or not (1 <= len(hour_str) <= 2)
    ):
        return None

    hour = int(hour_str)
    minute = int(minute_str)
    if allow_24 and hour == 24 and minute == 0:
        return time(0, 0), True
    if 0 <= hour <= 23 and 0 <= minute <= 59:
        return time(hour, minute), False
    return None


def to_intervals(
    day: str,
    start: str,
    end: str,
    tz: ZoneInfo,
    ref_monday: date,
    shifts: tuple[int, ...] = (0,),
) -> list[tuple[datetime, datetime]]:
    """Build timezone-aware [start, end) intervals for a weekly day/time window."""
    if not isinstance(day, str):
        return []
    day_offset = _WEEKDAYS.get(day.strip().casefold())
    if day_offset is None:
        return []

    parsed_start = _parse_hhmm(start, allow_24=False)
    parsed_end = _parse_hhmm(end, allow_24=True)
    if parsed_start is None or parsed_end is None:
        return []

    start_time, _ = parsed_start
    end_time, end_is_24 = parsed_end

    if not end_is_24 and start_time == end_time:
        return []

    ends_next_day = end_is_24 or end_time == time(0, 0) or end_time < start_time
    day_shift_for_end = 1 if ends_next_day else 0

    intervals: list[tuple[datetime, datetime]] = []
    for shift_days in shifts:
        start_date = ref_monday + timedelta(days=day_offset + shift_days)
        end_date = start_date + timedelta(days=day_shift_for_end)
        start_dt = datetime.combine(start_date, start_time, tzinfo=tz)
        end_dt = datetime.combine(end_date, end_time, tzinfo=tz)
        if end_dt > start_dt:
            intervals.append((start_dt, end_dt))
    return intervals


def best_overlap_minutes(
    app: Application,
    area: Area,
    slot_tz: str,
    as_of: str | date,
) -> tuple[int | None, str]:
    """Compute maximum single-window/single-slot overlap minutes, or None if unclear."""
    app_tz = _resolve_zone(app.availability_timezone)
    if app_tz is None:
        return None, "availability timezone is missing or unknown"

    workshop_tz = _resolve_zone(slot_tz)
    if workshop_tz is None:
        return None, f"workshop timezone '{slot_tz}' is missing or unknown"

    ref_monday = reference_monday(as_of)

    app_intervals: list[tuple[datetime, datetime]] = []
    for window in app.availability_windows:
        if not isinstance(window, dict):
            continue
        app_intervals.extend(
            to_intervals(
                window.get("day", ""),
                window.get("from", ""),
                window.get("to", ""),
                app_tz,
                ref_monday,
                shifts=(0,),
            )
        )
    if not app_intervals:
        return None, "no usable availability windows provided"

    slot_intervals: list[tuple[datetime, datetime]] = []
    for slot in area.open_slots:
        if not isinstance(slot, (list, tuple)) or len(slot) != 3:
            continue
        slot_day, slot_start, slot_end = slot
        slot_intervals.extend(
            to_intervals(
                slot_day,
                slot_start,
                slot_end,
                workshop_tz,
                ref_monday,
                shifts=WEEK_SHIFTS,
            )
        )
    if not slot_intervals:
        return None, f"no usable open slots configured for {area.area_id}"

    best_minutes = 0
    for a_start, a_end in app_intervals:
        for b_start, b_end in slot_intervals:
            overlap_start = max(a_start, b_start)
            overlap_end = min(a_end, b_end)
            if overlap_end > overlap_start:
                minutes = int((overlap_end - overlap_start).total_seconds() // 60)
                if minutes > best_minutes:
                    best_minutes = minutes

    return best_minutes, f"best single-slot overlap is {best_minutes} minutes"
