"""Identity field normalisation, grouping, and supersession for Brasswork."""

from collections import defaultdict
from datetime import date, datetime, timezone
import unicodedata

from brasswork.models import Application

_MIN_UTC_DATETIME = datetime.min.replace(tzinfo=timezone.utc)


def _clean_unicode_text(value: str | None) -> str:
    """Apply NFKC normalisation, strip Unicode format characters, and casefold."""
    if not isinstance(value, str):
        return ""
    normalized = unicodedata.normalize("NFKC", value)
    without_format = "".join(
        ch for ch in normalized if unicodedata.category(ch) != "Cf"
    )
    return without_format.casefold()


def normalise_name(value: str | None) -> str:
    """Return a comparable name key without modifying the original string."""
    return " ".join(_clean_unicode_text(value).split())


def normalise_email(value: str | None) -> str:
    """Return a comparable email key with no spaces or invisible format characters."""
    return "".join(_clean_unicode_text(value).split())


def normalise_phone(value: str | None) -> str:
    """Return a digit-only, last-10-digit phone comparison key."""
    if not isinstance(value, str):
        return ""
    normalized = unicodedata.normalize("NFKC", value)
    digits = "".join(ch for ch in normalized if "0" <= ch <= "9")
    return digits[-10:]


def _parse_dob(value: str) -> date | None:
    """Parse an ISO YYYY-MM-DD date of birth if valid, otherwise return None."""
    cleaned = value.strip()
    if not cleaned:
        return None
    try:
        return date.fromisoformat(cleaned)
    except ValueError:
        return None


def _parse_submitted_at(value: str) -> datetime | None:
    """Parse an ISO 8601 timestamp if it is timezone-aware, else return None."""
    cleaned = value.strip()
    if not cleaned:
        return None
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() is None:
        return None
    return dt


class _UnionFind:
    """Disjoint-set structure for transitive identity grouping."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, index: int) -> int:
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = self.parent[index]
        return index

    def union(self, a: int, b: int) -> None:
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a != root_b:
            self.parent[root_b] = root_a


def _submission_sort_key(
    app: Application, parsed_dt: datetime | None
) -> tuple[int, datetime, int, str]:
    """Build deterministic sort key: valid aware instant > unparsable, tie -> later line."""
    if parsed_dt is None:
        return (0, _MIN_UTC_DATETIME, app.line_number, app.application_id)
    return (1, parsed_dt, app.line_number, app.application_id)


def resolve(
    apps: list[Application],
) -> tuple[list[Application], list[tuple[str, str]], dict[str, list[str]]]:
    """Group repeat applications per person and return (current, superseded, possible_duplicates)."""
    if not apps:
        return [], [], {}

    keys = [
        (
            normalise_name(app.applicant_name),
            normalise_email(app.email),
            normalise_phone(app.phone),
            _parse_dob(app.date_of_birth),
        )
        for app in apps
    ]

    uf = _UnionFind(len(apps))
    for i in range(len(apps)):
        name_i, email_i, phone_i, dob_i = keys[i]
        if not name_i:
            continue
        for j in range(i + 1, len(apps)):
            name_j, email_j, phone_j, dob_j = keys[j]
            if name_i != name_j:
                continue
            email_match = bool(email_i and email_i == email_j)
            phone_match = bool(phone_i and phone_i == phone_j)
            if not (email_match or phone_match):
                continue
            if dob_i is not None and dob_j is not None and dob_i != dob_j:
                continue
            uf.union(i, j)

    groups: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(apps)):
        groups[uf.find(idx)].append(idx)

    parsed_times: list[datetime | None] = []
    for app in apps:
        dt = _parse_submitted_at(app.submitted_at)
        if dt is None and "unparsable submitted_at" not in app.issues:
            app.issues.append("unparsable submitted_at")
        parsed_times.append(dt)

    current_indices: list[int] = []
    superseded: list[tuple[str, str]] = []

    for member_indices in groups.values():
        latest_idx = max(
            member_indices,
            key=lambda idx: _submission_sort_key(apps[idx], parsed_times[idx]),
        )
        current_indices.append(latest_idx)
        latest_id = apps[latest_idx].application_id
        for idx in member_indices:
            if idx != latest_idx:
                superseded.append((apps[idx].application_id, latest_id))

    current_indices.sort(
        key=lambda idx: (apps[idx].line_number, apps[idx].application_id)
    )
    current = [apps[idx] for idx in current_indices]
    superseded.sort(key=lambda pair: (pair[0], pair[1]))

    possible_duplicates: dict[str, list[str]] = defaultdict(list)
    for pos_a in range(len(current_indices)):
        idx_a = current_indices[pos_a]
        name_a, email_a, phone_a, dob_a = keys[idx_a]
        id_a = apps[idx_a].application_id
        for pos_b in range(pos_a + 1, len(current_indices)):
            idx_b = current_indices[pos_b]
            name_b, email_b, phone_b, dob_b = keys[idx_b]
            id_b = apps[idx_b].application_id

            email_match = bool(email_a and email_a == email_b)
            phone_match = bool(phone_a and phone_a == phone_b)
            shared_contact = email_match or phone_match

            same_name_dob_no_contact = (
                bool(name_a and name_a == name_b)
                and dob_a is not None
                and dob_b is not None
                and dob_a == dob_b
                and not shared_contact
            )
            same_contact_diff_name = shared_contact and name_a != name_b

            if same_name_dob_no_contact or same_contact_diff_name:
                possible_duplicates[id_a].append(f"possible duplicate of {id_b}")
                possible_duplicates[id_b].append(f"possible duplicate of {id_a}")

    clean_duplicates = {
        app_id: sorted(set(reasons))
        for app_id, reasons in possible_duplicates.items()
    }
    return current, superseded, clean_duplicates
