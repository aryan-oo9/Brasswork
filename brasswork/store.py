"""Append-only SQLite store for human review decisions in Brasswork (`var/decisions.db`)."""

from contextlib import closing
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import io
from pathlib import Path
import sqlite3
from typing import Any

from brasswork.config import PROJECT_ROOT
from brasswork.models import ACTIONS

DEFAULT_DB_PATH: Path = PROJECT_ROOT / "var" / "decisions.db"

_ALLOWED_ACTIONS: frozenset[str] = frozenset(ACTIONS)
_ACTION_LIST_SQL: str = ", ".join(f"'{action}'" for action in ACTIONS)

_CREATE_DECISIONS_TABLE_SQL: str = f"""
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN ({_ACTION_LIST_SQL})),
    reason TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT '',
    staff_name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    app_fingerprint TEXT NOT NULL DEFAULT '',
    draft_fingerprint TEXT NOT NULL DEFAULT ''
);
"""

_CREATE_DECISIONS_INDEX_SQL: str = """
CREATE INDEX IF NOT EXISTS idx_decisions_application_id
ON decisions (application_id, id DESC);
"""

_INSERT_DECISION_SQL: str = """
INSERT INTO decisions (
    application_id,
    action,
    reason,
    note,
    staff_name,
    created_at,
    app_fingerprint,
    draft_fingerprint
) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
"""

_SELECT_COLUMNS: str = (
    "id, application_id, action, reason, note, staff_name, "
    "created_at, app_fingerprint, draft_fingerprint"
)

EXPORT_CSV_HEADER: tuple[str, ...] = (
    "id",
    "application_id",
    "action",
    "reason",
    "note",
    "staff_name",
    "created_at",
    "app_fingerprint",
    "draft_fingerprint",
    "is_current",
)

_FORMULA_PREFIX_CHARS: frozenset[str] = frozenset({"=", "+", "-", "@"})
_CONTROL_PREFIX_CHARS: frozenset[str] = frozenset({"\t", "\r"})


class StoreError(Exception):
    """Base error for validation and SQLite persistence failures in store."""


class StoreValidationError(StoreError, ValueError):
    """Raised when a decision payload or query argument fails validation."""


class StoreDatabaseError(StoreError, RuntimeError):
    """Raised when opening, initializing, or querying the SQLite store fails."""


@dataclass(frozen=True)
class DecisionRecord:
    """One immutable row from the append-only `decisions` table."""

    id: int
    application_id: str
    action: str
    reason: str
    note: str
    staff_name: str
    created_at: str
    app_fingerprint: str
    draft_fingerprint: str


def _require_non_empty_str(value: Any, *, field: str) -> str:
    """Validate a required non-blank string field without type coercion."""
    if not isinstance(value, str) or not value.strip():
        raise StoreValidationError(f"Field '{field}' must be a non-empty string.")
    return value.strip()


def _optional_str(value: Any, *, field: str) -> str:
    """Validate an optional string field, turning None cleanly into empty string."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise StoreValidationError(
            f"Field '{field}' must be a string or None, got {type(value).__name__}."
        )
    return value.strip()


def _normalise_created_at(value: str | None) -> str:
    """Validate an explicit ISO-8601 timestamp or generate UTC ISO timestamp."""
    if value is None:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")
    if not isinstance(value, str) or not value.strip():
        raise StoreValidationError("Field 'created_at' must be a non-empty ISO timestamp.")
    cleaned = value.strip()
    try:
        datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise StoreValidationError(
            f"Field 'created_at' must be a valid ISO-8601 timestamp, got {cleaned!r}."
        ) from exc
    return cleaned


def _connect_fresh(db_path: str | Path) -> sqlite3.Connection:
    """Ensure parent directory exists and open a dedicated per-operation connection."""
    target = Path(db_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(target, timeout=10.0)
        conn.row_factory = sqlite3.Row
    except (OSError, sqlite3.Error) as exc:
        raise StoreDatabaseError(
            f"Could not open SQLite decision store at {target}: {exc}"
        ) from exc
    return conn


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Create the append-only `decisions` table and index if missing."""
    conn.execute(_CREATE_DECISIONS_TABLE_SQL)
    conn.execute(_CREATE_DECISIONS_INDEX_SQL)


def _row_to_record(row: sqlite3.Row) -> DecisionRecord:
    """Convert a SQLite row into an immutable DecisionRecord."""
    return DecisionRecord(
        id=int(row["id"]),
        application_id=str(row["application_id"]),
        action=str(row["action"]),
        reason=str(row["reason"]),
        note=str(row["note"]),
        staff_name=str(row["staff_name"]),
        created_at=str(row["created_at"]),
        app_fingerprint=str(row["app_fingerprint"]),
        draft_fingerprint=str(row["draft_fingerprint"]),
    )


def init(db_path: str | Path = DEFAULT_DB_PATH) -> Path:
    """Initialize the SQLite database and `decisions` table safely (idempotent)."""
    target = Path(db_path)
    try:
        with closing(_connect_fresh(target)) as conn:
            with conn:
                _ensure_schema(conn)
    except StoreDatabaseError:
        raise
    except (OSError, sqlite3.Error) as exc:
        raise StoreDatabaseError(
            f"Could not initialize SQLite decision store at {target}: {exc}"
        ) from exc
    return target


def add_decision(
    application_id: str,
    action: str,
    *,
    staff_name: str,
    reason: str | None = None,
    note: str | None = None,
    app_fingerprint: str | None = None,
    draft_fingerprint: str | None = None,
    created_at: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> DecisionRecord:
    """Validate and append a new decision row without modifying prior history."""
    clean_app_id = _require_non_empty_str(application_id, field="application_id")
    clean_action = _require_non_empty_str(action, field="action")
    if clean_action not in _ALLOWED_ACTIONS:
        raise StoreValidationError(
            f"Unsupported action {clean_action!r}; must be one of {list(ACTIONS)}."
        )
    clean_staff = _require_non_empty_str(staff_name, field="staff_name")
    clean_reason = _optional_str(reason, field="reason")
    if clean_action == "decline" and not clean_reason:
        raise StoreValidationError(
            "A non-empty 'reason' is required when recording a 'decline' decision."
        )
    clean_note = _optional_str(note, field="note")
    clean_app_fp = _optional_str(app_fingerprint, field="app_fingerprint")
    clean_draft_fp = _optional_str(draft_fingerprint, field="draft_fingerprint")
    clean_created_at = _normalise_created_at(created_at)

    try:
        with closing(_connect_fresh(db_path)) as conn:
            with conn:
                _ensure_schema(conn)
                cursor = conn.execute(
                    _INSERT_DECISION_SQL,
                    (
                        clean_app_id,
                        clean_action,
                        clean_reason,
                        clean_note,
                        clean_staff,
                        clean_created_at,
                        clean_app_fp,
                        clean_draft_fp,
                    ),
                )
                new_id = int(cursor.lastrowid)
                row = conn.execute(
                    f"SELECT {_SELECT_COLUMNS} FROM decisions WHERE id = ?;",
                    (new_id,),
                ).fetchone()
    except StoreDatabaseError:
        raise
    except (OSError, sqlite3.Error) as exc:
        raise StoreDatabaseError(
            f"Could not write decision for {clean_app_id}: {exc}"
        ) from exc

    if row is None:
        raise StoreDatabaseError(
            f"Inserted decision row {new_id} could not be read back."
        )
    return _row_to_record(row)


def history(
    application_id: str | None = None,
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[DecisionRecord]:
    """Return full chronological append-only history (all apps or one application_id)."""
    clean_app_id: str | None = None
    if application_id is not None:
        clean_app_id = _require_non_empty_str(
            application_id, field="application_id"
        )

    try:
        with closing(_connect_fresh(db_path)) as conn:
            with conn:
                _ensure_schema(conn)
                if clean_app_id is None:
                    rows = conn.execute(
                        f"SELECT {_SELECT_COLUMNS} FROM decisions ORDER BY id ASC;"
                    ).fetchall()
                else:
                    rows = conn.execute(
                        f"SELECT {_SELECT_COLUMNS} FROM decisions "
                        "WHERE application_id = ? ORDER BY id ASC;",
                        (clean_app_id,),
                    ).fetchall()
    except StoreDatabaseError:
        raise
    except (OSError, sqlite3.Error) as exc:
        raise StoreDatabaseError(
            f"Could not query decision history: {exc}"
        ) from exc

    return [_row_to_record(row) for row in rows]


def latest(
    application_id: str,
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> DecisionRecord | None:
    """Return the newest decision row (highest id) for `application_id`, or None."""
    clean_app_id = _require_non_empty_str(application_id, field="application_id")

    try:
        with closing(_connect_fresh(db_path)) as conn:
            with conn:
                _ensure_schema(conn)
                row = conn.execute(
                    f"SELECT {_SELECT_COLUMNS} FROM decisions "
                    "WHERE application_id = ? ORDER BY id DESC LIMIT 1;",
                    (clean_app_id,),
                ).fetchone()
    except StoreDatabaseError:
        raise
    except (OSError, sqlite3.Error) as exc:
        raise StoreDatabaseError(
            f"Could not query latest decision for {clean_app_id}: {exc}"
        ) from exc

    return _row_to_record(row) if row is not None else None


def sanitize_csv_cell(value: str) -> str:
    """Prefix spreadsheet formula starters with `'`, ignoring leading whitespace/control chars.

    Applied to exported user-controlled text cells (`application_id`, `reason`, `note`,
    `staff_name`) so spreadsheet apps treat formula-like strings (`=`, `+`, `-`, `@`, leading
    tab/CR, or whitespace/control chars before them) as literal text while leaving ordinary
    text and stored SQLite records untouched.
    """
    if not value:
        return value
    if value[0] in _CONTROL_PREFIX_CHARS:
        return "'" + value
    idx = 0
    length = len(value)
    while idx < length and (value[idx].isspace() or ord(value[idx]) < 32):
        idx += 1
    if idx < length and value[idx] in _FORMULA_PREFIX_CHARS:
        return "'" + value
    return value


def export_csv(
    output_path: str | Path | None = None,
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> str:
    """Export complete append-only decision history as UTF-8 CSV with `is_current`."""
    target_db = Path(db_path)
    if not target_db.exists():
        records: list[DecisionRecord] = []
    else:
        records = history(db_path=target_db)

    latest_id_by_app: dict[str, int] = {}
    for rec in records:
        prev_id = latest_id_by_app.get(rec.application_id)
        if prev_id is None or rec.id > prev_id:
            latest_id_by_app[rec.application_id] = rec.id

    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(EXPORT_CSV_HEADER)
    for rec in records:
        is_current = "true" if rec.id == latest_id_by_app[rec.application_id] else "false"
        writer.writerow(
            [
                rec.id,
                sanitize_csv_cell(rec.application_id),
                rec.action,
                sanitize_csv_cell(rec.reason),
                sanitize_csv_cell(rec.note),
                sanitize_csv_cell(rec.staff_name),
                rec.created_at,
                rec.app_fingerprint,
                rec.draft_fingerprint,
                is_current,
            ]
        )

    csv_text = buffer.getvalue()
    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8", newline="") as handle:
            handle.write(csv_text)
    return csv_text
