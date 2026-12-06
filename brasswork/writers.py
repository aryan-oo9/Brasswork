"""Output file writers for Brasswork."""

from collections.abc import Callable, Iterable, Mapping, Sequence
import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TextIO

from brasswork.models import Reject, RuleResult

REJECTED_HEADER: tuple[str, str, str] = ("line_number", "application_id", "reason")
SUPERSEDED_HEADER: tuple[str, str] = ("application_id", "replaced_by")
RULE_CHECKS_HEADER: tuple[str, str, str, str, str] = (
    "application_id",
    "area_id",
    "check",
    "result",
    "detail",
)


def _write_text_atomic(
    path: str | Path,
    write_fn: Callable[[TextIO], None],
) -> Path:
    """Write a UTF-8 text file atomically via a temporary file in target.parent."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            write_fn(handle)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return target


def _write_csv_atomic(
    path: str | Path,
    header: Sequence[str],
    rows: Iterable[Sequence[object]],
) -> Path:
    """Write rows to a UTF-8 CSV file atomically via a temporary file."""
    def _write(handle: TextIO) -> None:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)

    return _write_text_atomic(path, _write)


def write_rejected(path: str | Path, rejects: list[Reject]) -> Path:
    """Write rejected input records atomically to a UTF-8 CSV file."""
    rows = [(item.line_number, item.application_id, item.reason) for item in rejects]
    return _write_csv_atomic(path, REJECTED_HEADER, rows)


def write_superseded(
    path: str | Path,
    superseded: Sequence[tuple[str, str]],
) -> Path:
    """Write superseded (application_id, replaced_by) pairs atomically to CSV."""
    ordered = sorted(superseded, key=lambda pair: (pair[0], pair[1]))
    return _write_csv_atomic(path, SUPERSEDED_HEADER, ordered)


def write_rule_checks(
    path: str | Path,
    results: Sequence[RuleResult],
) -> Path:
    """Write deterministic rule check results atomically to a UTF-8 CSV file."""
    rows = [
        (item.application_id, item.area_id, item.check, item.result, item.detail)
        for item in results
    ]
    return _write_csv_atomic(path, RULE_CHECKS_HEADER, rows)


def write_drafts(
    path: str | Path,
    drafts: Sequence[Mapping[str, Any]],
) -> Path:
    """Write finalised draft objects atomically as UTF-8 JSONL (one line per draft)."""
    def _write(handle: TextIO) -> None:
        for draft in drafts:
            handle.write(json.dumps(dict(draft), ensure_ascii=False) + "\n")

    return _write_text_atomic(path, _write)
