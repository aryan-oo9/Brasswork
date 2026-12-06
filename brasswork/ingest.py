"""Input file loading for applications JSONL and areas JSON."""

import json
from pathlib import Path
from typing import Any

from brasswork.models import Application, Area, Reject


class IngestError(ValueError):
    """Raised when a required input file cannot be read or has invalid structure."""


def read_jsonl_lines(
    path: str | Path,
) -> tuple[list[tuple[int, dict[str, Any]]], list[Reject]]:
    """Read a JSONL file line by line, isolating malformed lines as Reject records."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Applications file not found: {file_path}")

    records: list[tuple[int, dict[str, Any]]] = []
    rejects: list[Reject] = []

    with file_path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            try:
                text = raw_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                rejects.append(
                    Reject(
                        line_number=line_number,
                        application_id="",
                        reason=f"invalid UTF-8 at byte {exc.start}",
                    )
                )
                continue

            stripped = text.strip()
            if not stripped:
                rejects.append(
                    Reject(
                        line_number=line_number,
                        application_id="",
                        reason="empty line",
                    )
                )
                continue

            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                rejects.append(
                    Reject(
                        line_number=line_number,
                        application_id="",
                        reason=f"invalid JSON: {exc.msg}",
                    )
                )
                continue

            if not isinstance(parsed, dict):
                rejects.append(
                    Reject(
                        line_number=line_number,
                        application_id="",
                        reason=f"expected JSON object, got {type(parsed).__name__}",
                    )
                )
                continue

            records.append((line_number, parsed))

    return records, rejects


def _require_non_empty_str(obj: dict[str, Any], key: str, context: str) -> str:
    """Extract a required non-empty string field from a JSON object."""
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise IngestError(f"Missing or invalid string field '{key}' in {context}")
    return value.strip()


def _require_int(obj: dict[str, Any], key: str, context: str) -> int:
    """Extract a required integer field (rejecting booleans) from a JSON object."""
    value = obj.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise IngestError(f"Missing or invalid integer field '{key}' in {context}")
    return value


def _parse_open_slots(raw_slots: Any, context: str) -> list[tuple[str, str, str]]:
    """Convert raw JSON open_slots lists into (day, start, end) tuples."""
    if not isinstance(raw_slots, list):
        raise IngestError(f"Field 'open_slots' must be a list in {context}")

    slots: list[tuple[str, str, str]] = []
    for item in raw_slots:
        if (
            not isinstance(item, (list, tuple))
            or len(item) != 3
            or not all(isinstance(part, str) and part.strip() for part in item)
        ):
            raise IngestError(
                f"Each open_slots entry must be 3 non-empty strings in {context}"
            )
        slots.append((item[0].strip(), item[1].strip(), item[2].strip()))
    return slots


def _parse_area(raw_area: Any, index: int) -> Area:
    """Convert one raw JSON area object into an Area dataclass."""
    context = f"areas[{index}]"
    if not isinstance(raw_area, dict):
        raise IngestError(f"Expected object for {context}")

    area_id = _require_non_empty_str(raw_area, "area_id", context)
    context = f"area '{area_id}'"

    name = _require_non_empty_str(raw_area, "name", context)
    min_age = _require_int(raw_area, "min_age", context)
    guardian_below = _require_int(raw_area, "guardian_below", context)
    induction = _require_non_empty_str(raw_area, "induction", context)
    status = _require_non_empty_str(raw_area, "status", context)
    open_slots = _parse_open_slots(raw_area.get("open_slots"), context)

    capacity = raw_area.get("capacity")
    if capacity is not None and (not isinstance(capacity, int) or isinstance(capacity, bool)):
        raise IngestError(f"Invalid optional integer 'capacity' in {context}")

    closed_until = raw_area.get("closed_until")
    if closed_until is not None and not isinstance(closed_until, str):
        raise IngestError(f"Invalid optional string 'closed_until' in {context}")

    raw_note = raw_area.get("note")
    if raw_note is None:
        note = ""
    elif isinstance(raw_note, str):
        note = raw_note
    else:
        raise IngestError(f"Invalid optional string 'note' in {context}")

    return Area(
        area_id=area_id,
        name=name,
        min_age=min_age,
        guardian_below=guardian_below,
        induction=induction,
        open_slots=open_slots,
        status=status,
        capacity=capacity,
        closed_until=closed_until,
        note=note,
    )


def load_areas(path: str | Path) -> tuple[dict[str, Area], str, str]:
    """Load areas.json into (areas_by_id, as_of, slot_timezone)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Areas file not found: {file_path}")

    try:
        raw_text = file_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IngestError(f"Malformed areas JSON in {file_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise IngestError(f"Expected top-level JSON object in {file_path}")

    as_of = _require_non_empty_str(data, "as_of", "areas.json")
    slot_timezone = _require_non_empty_str(data, "slot_timezone", "areas.json")

    raw_areas = data.get("areas")
    if not isinstance(raw_areas, list) or not raw_areas:
        raise IngestError("Field 'areas' must be a non-empty list in areas.json")

    areas: dict[str, Area] = {}
    for index, raw_area in enumerate(raw_areas):
        area = _parse_area(raw_area, index)
        if area.area_id in areas:
            raise IngestError(f"Duplicate area_id '{area.area_id}' in areas.json")
        areas[area.area_id] = area

    return areas, as_of, slot_timezone


def _optional_str(
    mapping: dict[str, Any],
    key: str,
    issue_label: str,
    issues: list[str],
) -> str:
    """Extract an optional string field, recording a type issue if malformed."""
    if key not in mapping or mapping[key] is None:
        return ""
    value = mapping[key]
    if not isinstance(value, str):
        issues.append(f"{issue_label} has invalid type {type(value).__name__}")
        return ""
    return value


def _optional_nullable_str(
    mapping: dict[str, Any],
    key: str,
    issue_label: str,
    issues: list[str],
) -> str | None:
    """Extract an optional nullable string field, recording a type issue if malformed."""
    if key not in mapping or mapping[key] is None:
        return None
    value = mapping[key]
    if not isinstance(value, str):
        issues.append(f"{issue_label} has invalid type {type(value).__name__}")
        return None
    return value


def _optional_int(
    mapping: dict[str, Any],
    key: str,
    issue_label: str,
    issues: list[str],
) -> int | None:
    """Extract an optional integer field (rejecting bool), recording type issues."""
    if key not in mapping or mapping[key] is None:
        return None
    value = mapping[key]
    if not isinstance(value, int) or isinstance(value, bool):
        issues.append(f"{issue_label} has invalid type {type(value).__name__}")
        return None
    return value


def _optional_str_dict(
    raw_value: Any,
    issue_label: str,
    issues: list[str],
) -> dict[str, str] | None:
    """Extract an optional object with string fields, tolerating wrong types."""
    if raw_value is None:
        return None
    if not isinstance(raw_value, dict):
        issues.append(f"{issue_label} has invalid type {type(raw_value).__name__}")
        return None
    cleaned: dict[str, str] = {}
    for k, v in raw_value.items():
        if not isinstance(k, str):
            continue
        if v is None:
            cleaned[k] = ""
        elif isinstance(v, str):
            cleaned[k] = v
        else:
            issues.append(f"{issue_label}.{k} has invalid type {type(v).__name__}")
            cleaned[k] = ""
    return cleaned


def _parse_availability(
    raw_availability: Any,
    issues: list[str],
) -> tuple[str | None, list[dict[str, str]], str]:
    """Extract availability fields tolerantly, recording issues for bad types."""
    if raw_availability is None:
        return None, [], ""
    if not isinstance(raw_availability, dict):
        issues.append(
            f"availability has invalid type {type(raw_availability).__name__}"
        )
        return None, [], ""

    timezone = _optional_nullable_str(
        raw_availability, "timezone", "availability.timezone", issues
    )
    notes = _optional_str(raw_availability, "notes", "availability.notes", issues)

    windows: list[dict[str, str]] = []
    raw_windows = raw_availability.get("windows")
    if raw_windows is not None:
        if not isinstance(raw_windows, list):
            issues.append(
                f"availability.windows has invalid type {type(raw_windows).__name__}"
            )
        else:
            for item in raw_windows:
                if not isinstance(item, dict):
                    issues.append("availability.windows contains non-object entry")
                    continue
                day = item.get("day")
                start = item.get("from")
                end = item.get("to")
                if (
                    not isinstance(day, str)
                    or not isinstance(start, str)
                    or not isinstance(end, str)
                ):
                    issues.append("availability.windows entry has non-string field")
                    continue
                windows.append({"day": day, "from": start, "to": end})

    return timezone, windows, notes


def _parse_inductions(
    raw_inductions: Any,
    issues: list[str],
) -> list[dict[str, str]]:
    """Extract induction records tolerantly, recording issues for bad types."""
    if raw_inductions is None:
        return []
    if not isinstance(raw_inductions, list):
        issues.append(f"inductions has invalid type {type(raw_inductions).__name__}")
        return []

    parsed: list[dict[str, str]] = []
    for item in raw_inductions:
        if not isinstance(item, dict):
            issues.append("inductions contains non-object entry")
            continue
        code = item.get("induction")
        completed_on = item.get("completed_on")
        if not isinstance(code, str) or not isinstance(completed_on, str):
            issues.append("inductions entry has non-string field")
            continue
        parsed.append({"induction": code, "completed_on": completed_on})
    return parsed


def _non_empty_str_or_none(value: Any) -> str | None:
    """Return stripped string if value is a non-empty string, else None."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _validate_and_build_application(
    line_number: int,
    raw: dict[str, Any],
    seen_ids: dict[str, int],
) -> tuple[Application | None, Reject | None]:
    """Validate required fields and build a tolerant Application or Reject."""
    app_id = _non_empty_str_or_none(raw.get("application_id"))
    if app_id is None:
        return None, Reject(
            line_number=line_number,
            application_id="",
            reason="missing or invalid application_id",
        )

    if app_id in seen_ids:
        return None, Reject(
            line_number=line_number,
            application_id=app_id,
            reason=f"duplicate application_id (first seen at line {seen_ids[app_id]})",
        )
    seen_ids[app_id] = line_number

    raw_applicant = raw.get("applicant")
    if not isinstance(raw_applicant, dict):
        return None, Reject(
            line_number=line_number,
            application_id=app_id,
            reason="missing or invalid applicant object",
        )

    applicant_name = _non_empty_str_or_none(raw_applicant.get("name"))
    if applicant_name is None:
        return None, Reject(
            line_number=line_number,
            application_id=app_id,
            reason="missing or blank applicant name",
        )

    issues: list[str] = []
    email = _optional_str(raw_applicant, "email", "applicant.email", issues)
    phone = _optional_str(raw_applicant, "phone", "applicant.phone", issues)
    if not email.strip() and not phone.strip():
        return None, Reject(
            line_number=line_number,
            application_id=app_id,
            reason="missing contact method (email or phone required)",
        )

    raw_areas = raw.get("requested_areas")
    if not isinstance(raw_areas, list) or not raw_areas:
        return None, Reject(
            line_number=line_number,
            application_id=app_id,
            reason="missing or empty requested_areas",
        )

    requested_areas: list[str] = []
    for area_item in raw_areas:
        cleaned_area = _non_empty_str_or_none(area_item)
        if cleaned_area is None:
            return None, Reject(
                line_number=line_number,
                application_id=app_id,
                reason="requested_areas must contain non-empty strings",
            )
        requested_areas.append(cleaned_area)

    submitted_at = _optional_str(raw, "submitted_at", "submitted_at", issues)
    channel = _optional_str(raw, "channel", "channel", issues)
    date_of_birth = _optional_str(
        raw_applicant, "date_of_birth", "applicant.date_of_birth", issues
    )
    stated_age = _optional_int(
        raw_applicant, "stated_age", "applicant.stated_age", issues
    )
    guardian = _optional_str_dict(raw.get("guardian"), "guardian", issues)
    availability_timezone, availability_windows, availability_notes = (
        _parse_availability(raw.get("availability"), issues)
    )
    experience = _optional_str(raw, "experience", "experience", issues)
    project_idea = _optional_str(raw, "project_idea", "project_idea", issues)
    inductions = _parse_inductions(raw.get("inductions"), issues)
    emergency_contact = _optional_str_dict(
        raw.get("emergency_contact"), "emergency_contact", issues
    )

    app = Application(
        application_id=app_id,
        line_number=line_number,
        submitted_at=submitted_at,
        channel=channel,
        applicant_name=applicant_name,
        email=email,
        phone=phone,
        date_of_birth=date_of_birth,
        stated_age=stated_age,
        guardian=guardian,
        requested_areas=requested_areas,
        availability_timezone=availability_timezone,
        availability_windows=availability_windows,
        availability_notes=availability_notes,
        experience=experience,
        project_idea=project_idea,
        inductions=inductions,
        emergency_contact=emergency_contact,
        issues=issues,
    )
    return app, None


def read_applications(
    path: str | Path,
) -> tuple[list[Application], list[Reject]]:
    """Read and validate an applications JSONL file into Applications and Rejects."""
    records, rejects = read_jsonl_lines(path)
    applications: list[Application] = []
    all_rejects: list[Reject] = list(rejects)
    seen_ids: dict[str, int] = {}

    for line_number, raw in records:
        app, reject = _validate_and_build_application(line_number, raw, seen_ids)
        if reject is not None:
            all_rejects.append(reject)
        elif app is not None:
            applications.append(app)

    all_rejects.sort(key=lambda item: item.line_number)
    return applications, all_rejects
