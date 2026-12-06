"""Evaluation runner and Markdown report generator for Brasswork (`python -m brasswork.evaluate`)."""

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import logging
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any

from brasswork.config import ConfigError, LLMSettings, load_llm_settings
from brasswork.drafter import (
    MAX_CONSECUTIVE_ENDPOINT_FAILURES,
    ChatFn,
    DrafterError,
    draft_applications,
)
from brasswork.ingest import IngestError, load_areas
from brasswork.llm_client import LLMError, QuotaExhaustedError
from brasswork.metrics import (
    consistency,
    exact_match,
    format_metric,
    review_scores,
    tag_scores,
)
from brasswork.models import TAGS, Application, Area
from brasswork.prompts import PROMPT_VERSION
from brasswork.writers import _write_text_atomic

LOGGER = logging.getLogger(__name__)

DEFAULT_INPUT_DIR = Path("data")
DEFAULT_OUTPUT_DIR = Path("output")
DEFAULT_EVAL_FILENAME = "eval.md"
DEFAULT_CHECKPOINT_DIR: Path = (
    Path(__file__).resolve().parents[1] / "var" / "eval_checkpoints"
)

_ALLOWED_TAGS: frozenset[str] = frozenset(TAGS)
_DROPPED_TAG_RE = re.compile(r"^dropped unknown tag '(.+)'$")
_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_COMPLETED_SOURCES: frozenset[str] = frozenset(
    {"llm_fresh", "invalid_response_fallback", "offline"}
)
_EVALUATED_SOURCES: frozenset[str] = frozenset({"llm_fresh", "cache_hit", "offline"})
_FALLBACK_SOURCES: frozenset[str] = frozenset(
    {
        "invalid_response_fallback",
        "endpoint_failure_fallback",
        "circuit_breaker_fallback",
    }
)


class EvalError(ValueError):
    """Raised when evaluation inputs, flags, checkpoints, or sample records are invalid."""


@dataclass(frozen=True)
class LabelledSample:
    """One ground-truth record from data/labelled_sample.jsonl."""

    sample_id: str
    experience: str
    project_idea: str
    availability_notes: str
    expected_tags: tuple[str, ...]
    expected_needs_review: bool

    def to_application(self) -> Application:
        """Convert this labelled sample into an untagged Application."""
        return Application(
            application_id=self.sample_id,
            experience=self.experience,
            project_idea=self.project_idea,
            availability_notes=self.availability_notes,
        )


@dataclass(frozen=True)
class SampleOutcome:
    """Recorded drafting output, provenance, and latency for one run item."""

    sample: LabelledSample
    draft: dict[str, Any]
    source: str
    latency_seconds: float | None
    dropped_unknown_tags: tuple[str, ...]
    model: str = ""
    prompt_version: str = ""
    resumed: bool = False


@dataclass(frozen=True)
class SingleRunResult:
    """Structured results for one pass over all labelled samples."""

    run_index: int
    planned_count: int
    outcomes: tuple[SampleOutcome, ...]
    unfinished_sample_ids: tuple[str, ...]
    counts: dict[str, int]
    stopped_early: bool
    models_used: tuple[str, ...]
    prompt_versions_used: tuple[str, ...]

    @property
    def is_complete(self) -> bool:
        """True only when every planned sample in this run has a recorded outcome."""
        return (
            len(self.outcomes) == self.planned_count
            and not self.unfinished_sample_ids
        )

    @property
    def evaluated_outcomes(self) -> list[SampleOutcome]:
        """Samples included in model/offline quality metrics (excludes fallback drafts)."""
        return [item for item in self.outcomes if item.source in _EVALUATED_SOURCES]

    @property
    def excluded_outcomes(self) -> list[SampleOutcome]:
        """Fallback samples excluded from LLM model quality metrics."""
        return [item for item in self.outcomes if item.source in _FALLBACK_SOURCES]


def _samples_fingerprint(samples: Sequence[LabelledSample]) -> str:
    """Compute a deterministic SHA-256 hash of the validated labelled sample list."""
    canonical = json.dumps(
        [
            {
                "sample_id": s.sample_id,
                "experience": s.experience,
                "project_idea": s.project_idea,
                "availability_notes": s.availability_notes,
                "expected_tags": list(s.expected_tags),
                "expected_needs_review": s.expected_needs_review,
            }
            for s in samples
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_checkpoint_path(
    eval_name: str,
    model: str,
    prompt_version: str,
    *,
    checkpoint_dir: str | Path = DEFAULT_CHECKPOINT_DIR,
) -> Path:
    """Build deterministic checkpoint file path under var/eval_checkpoints/."""
    stem = Path(eval_name).stem or "eval"
    model_slug = _SAFE_SLUG_RE.sub("_", model).strip("_") or "model"
    version_slug = _SAFE_SLUG_RE.sub("_", prompt_version).strip("_") or "v"
    return Path(checkpoint_dir) / f"{stem}__{model_slug}__v{version_slug}.json"


def _entry_key(run_index: int, sample_id: str) -> str:
    return f"{run_index}:{sample_id}"


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _save_checkpoint(path: Path, state: Mapping[str, Any]) -> None:
    """Persist checkpoint JSON atomically without leaving partial files."""
    serialized = json.dumps(dict(state), ensure_ascii=False, indent=2) + "\n"
    _write_text_atomic(path, lambda handle: handle.write(serialized))


def _load_checkpoint(
    path: Path,
    *,
    samples: Sequence[LabelledSample],
    sample_sha256: str,
    target_runs: int,
    model: str,
    prompt_version: str,
) -> dict[str, Any]:
    """Load and validate an existing evaluation checkpoint for resume."""
    if not path.is_file():
        raise EvalError(
            f"Checkpoint file not found for --resume: {path}. "
            "Run without --resume to start a fresh evaluation."
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvalError(f"Could not read checkpoint file {path}: {exc}") from exc

    if not isinstance(data, dict) or data.get("checkpoint_version") != 1:
        raise EvalError(f"Unsupported or invalid checkpoint format in {path}.")

    if data.get("sample_sha256") != sample_sha256:
        raise EvalError(
            f"Checkpoint {path.name} does not match the current labelled_sample.jsonl contents."
        )
    if data.get("target_runs") != target_runs:
        raise EvalError(
            f"Checkpoint {path.name} recorded target_runs={data.get('target_runs')}, "
            f"cannot resume with --runs {target_runs}."
        )
    if data.get("model") != model:
        raise EvalError(
            f"Checkpoint {path.name} was recorded with model '{data.get('model')}', "
            f"not '{model}'. Use the original model or run without --resume."
        )
    if data.get("prompt_version") != prompt_version:
        raise EvalError(
            f"Checkpoint {path.name} was recorded with prompt v{data.get('prompt_version')}, "
            f"not v{prompt_version}. Start a fresh run without --resume."
        )

    raw_entries = data.get("entries")
    if not isinstance(raw_entries, dict):
        raise EvalError(f"Checkpoint {path.name} is missing 'entries'.")

    valid_ids = {s.sample_id for s in samples}
    cleaned_entries: dict[str, dict[str, Any]] = {}
    for key, entry in raw_entries.items():
        if not isinstance(entry, dict):
            continue
        source = entry.get("source")
        sample_id = entry.get("sample_id")
        run_index = entry.get("run_index")
        draft = entry.get("draft")
        if (
            isinstance(run_index, int)
            and 1 <= run_index <= target_runs
            and isinstance(sample_id, str)
            and sample_id in valid_ids
            and isinstance(draft, dict)
            and source in _COMPLETED_SOURCES
        ):
            cleaned_entries[_entry_key(run_index, sample_id)] = entry

    data["entries"] = cleaned_entries
    return data


def load_labelled_sample(path: str | Path) -> list[LabelledSample]:
    """Load and strictly validate records from `labelled_sample.jsonl`."""
    sample_path = Path(path)
    if not sample_path.is_file():
        raise EvalError(f"Labelled sample file not found: {sample_path}")

    raw_bytes = sample_path.read_bytes()
    samples: list[LabelledSample] = []
    seen_ids: set[str] = set()

    for line_no, raw_line in enumerate(raw_bytes.splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            text = raw_line.decode("utf-8")
            obj = json.loads(text)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EvalError(
                f"Malformed JSON/UTF-8 in {sample_path.name} at line {line_no}: {exc}"
            ) from exc

        if not isinstance(obj, dict):
            raise EvalError(
                f"Line {line_no} in {sample_path.name} must be a JSON object."
            )

        sample_id = obj.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise EvalError(
                f"Line {line_no} in {sample_path.name} is missing a valid 'sample_id'."
            )
        clean_id = sample_id.strip()
        if clean_id in seen_ids:
            raise EvalError(
                f"Duplicate sample_id '{clean_id}' at line {line_no} in {sample_path.name}."
            )
        seen_ids.add(clean_id)

        experience = obj.get("experience", "")
        project_idea = obj.get("project_idea", "")
        if not isinstance(experience, str) or not isinstance(project_idea, str):
            raise EvalError(
                f"Line {line_no} ({clean_id}) must have string 'experience' and 'project_idea'."
            )

        availability_notes = ""
        if "availability_notes" in obj:
            raw_notes = obj["availability_notes"]
            if not isinstance(raw_notes, str):
                raise EvalError(
                    f"Line {line_no} ({clean_id}) 'availability_notes' must be a string."
                )
            availability_notes = raw_notes
        elif isinstance(obj.get("availability"), Mapping):
            nested_notes = obj["availability"].get("notes", "")
            if not isinstance(nested_notes, str):
                raise EvalError(
                    f"Line {line_no} ({clean_id}) 'availability.notes' must be a string."
                )
            availability_notes = nested_notes

        raw_tags = obj.get("expected_tags")
        if not isinstance(raw_tags, list):
            raise EvalError(
                f"Line {line_no} ({clean_id}) must have list 'expected_tags'."
            )
        cleaned_tags: list[str] = []
        for tag in raw_tags:
            if not isinstance(tag, str) or tag not in _ALLOWED_TAGS:
                raise EvalError(
                    f"Line {line_no} ({clean_id}) has invalid expected tag {tag!r}."
                )
            cleaned_tags.append(tag)

        expected_needs_review = obj.get("expected_needs_review")
        if not isinstance(expected_needs_review, bool):
            raise EvalError(
                f"Line {line_no} ({clean_id}) 'expected_needs_review' must be a strict bool."
            )

        samples.append(
            LabelledSample(
                sample_id=clean_id,
                experience=experience,
                project_idea=project_idea,
                availability_notes=availability_notes,
                expected_tags=tuple(cleaned_tags),
                expected_needs_review=expected_needs_review,
            )
        )

    if not samples:
        raise EvalError(f"Labelled sample file is empty: {sample_path}")
    return samples


def summarise_latencies(latencies: Sequence[float]) -> dict[str, int | float | None]:
    """Compute count, mean, median, min, and max latencies in seconds."""
    if not latencies:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(latencies),
        "mean": statistics.mean(latencies),
        "median": statistics.median(latencies),
        "min": min(latencies),
        "max": max(latencies),
    }


def _extract_dropped_unknown_tags(draft: Mapping[str, Any]) -> tuple[str, ...]:
    """Collect unknown tags recorded as dropped by finalise_draft in review_reasons."""
    dropped: list[str] = []
    for reason in draft.get("review_reasons", ()):
        if isinstance(reason, str):
            match = _DROPPED_TAG_RE.match(reason.strip())
            if match:
                dropped.append(match.group(1))
    return tuple(dropped)


def _outcome_from_checkpoint_entry(
    sample: LabelledSample,
    entry: Mapping[str, Any],
) -> SampleOutcome:
    """Reconstruct a SampleOutcome from a persisted checkpoint record."""
    draft = dict(entry["draft"])
    raw_lat = entry.get("latency_seconds")
    latency = float(raw_lat) if isinstance(raw_lat, (int, float)) else None
    raw_dropped = entry.get("dropped_unknown_tags", ())
    dropped = tuple(str(t) for t in raw_dropped if isinstance(t, str))
    return SampleOutcome(
        sample=sample,
        draft=draft,
        source=str(entry["source"]),
        latency_seconds=latency,
        dropped_unknown_tags=dropped or _extract_dropped_unknown_tags(draft),
        model=str(entry.get("model", draft.get("model", ""))),
        prompt_version=str(entry.get("prompt_version", "")),
        resumed=True,
    )


def _execute_one_run(
    samples: Sequence[LabelledSample],
    areas: Mapping[str, Area],
    *,
    run_index: int,
    offline: bool,
    settings: LLMSettings | None,
    chat_fn: ChatFn | None,
    max_consecutive_failures: int,
    clock_fn: Callable[[], float] = time.perf_counter,
    checkpoint_state: dict[str, Any] | None = None,
    checkpoint_path: Path | None = None,
    resume: bool = False,
) -> tuple[SingleRunResult, str | None]:
    """Execute one pass over `samples`, saving completed items incrementally."""
    outcomes: list[SampleOutcome] = []
    unfinished_ids: list[str] = []
    counts: dict[str, int] = {
        "total": len(samples),
        "offline": 0,
        "llm_fresh": 0,
        "resumed_from_checkpoint": 0,
        "cache_hit": 0,
        "invalid_response_fallback": 0,
        "endpoint_failure_fallback": 0,
        "circuit_breaker_fallback": 0,
    }
    consecutive_endpoint_failures = 0
    had_live_success = False
    circuit_open = False
    halted_reason: str | None = None

    existing_entries: dict[str, dict[str, Any]] = (
        checkpoint_state.get("entries", {}) if checkpoint_state is not None else {}
    )

    for sample_pos, sample in enumerate(samples):
        app = sample.to_application()

        if offline:
            t0 = clock_fn()
            drafts, _stats = draft_applications(
                [app],
                areas,
                offline=True,
                use_cache=False,
            )
            elapsed = max(0.0, clock_fn() - t0)
            draft = drafts[0]
            counts["offline"] += 1
            outcomes.append(
                SampleOutcome(
                    sample=sample,
                    draft=draft,
                    source="offline",
                    latency_seconds=elapsed,
                    dropped_unknown_tags=_extract_dropped_unknown_tags(draft),
                )
            )
            continue

        key = _entry_key(run_index, sample.sample_id)
        if resume and key in existing_entries:
            outcome = _outcome_from_checkpoint_entry(sample, existing_entries[key])
            outcomes.append(outcome)
            counts[outcome.source] = counts.get(outcome.source, 0) + 1
            counts["resumed_from_checkpoint"] += 1
            if outcome.source == "llm_fresh":
                had_live_success = True
            continue

        if halted_reason is not None:
            unfinished_ids.append(sample.sample_id)
            continue

        if circuit_open:
            fallback_drafts, _stats = draft_applications(
                [app],
                areas,
                offline=True,
                use_cache=False,
            )
            draft = fallback_drafts[0]
            draft["needs_review"] = True
            draft["review_reasons"] = list(
                dict.fromkeys(
                    [
                        *draft["review_reasons"],
                        "model endpoint calls stopped after consecutive failures",
                    ]
                )
            )
            counts["circuit_breaker_fallback"] += 1
            outcomes.append(
                SampleOutcome(
                    sample=sample,
                    draft=draft,
                    source="circuit_breaker_fallback",
                    latency_seconds=None,
                    dropped_unknown_tags=_extract_dropped_unknown_tags(draft),
                    model="",
                    prompt_version=PROMPT_VERSION,
                )
            )
            continue

        # Bypass disk cache during evaluation so production cache stays intact.
        t0 = clock_fn()
        try:
            drafts, stats = draft_applications(
                [app],
                areas,
                offline=False,
                settings=settings,
                cache=None,
                use_cache=False,
                chat_fn=chat_fn,
                max_consecutive_failures=max_consecutive_failures,
            )
        except QuotaExhaustedError as exc:
            halted_reason = str(exc)
            LOGGER.error(
                "Stopping evaluation immediately at Run %d (%s): %s",
                run_index,
                sample.sample_id,
                halted_reason,
            )
            unfinished_ids.extend(s.sample_id for s in samples[sample_pos:])
            if checkpoint_state is not None and checkpoint_path is not None:
                checkpoint_state["status"] = "incomplete"
                checkpoint_state["stop_reason"] = halted_reason
                checkpoint_state["updated_at"] = _now_iso()
                _save_checkpoint(checkpoint_path, checkpoint_state)
            break

        elapsed = max(0.0, clock_fn() - t0)
        draft = drafts[0]
        dropped = _extract_dropped_unknown_tags(draft)

        if stats.llm_fresh == 1:
            source = "llm_fresh"
            counts["llm_fresh"] += 1
            consecutive_endpoint_failures = 0
            had_live_success = True
            recorded_latency: float | None = elapsed
            entry_model = settings.model  # type: ignore[union-attr]
        elif stats.cache_hits == 1:
            source = "cache_hit"
            counts["cache_hit"] += 1
            recorded_latency = None
            entry_model = settings.model  # type: ignore[union-attr]
        elif stats.invalid_response_fallbacks == 1:
            source = "invalid_response_fallback"
            counts["invalid_response_fallback"] += 1
            recorded_latency = None
            entry_model = ""
        else:
            source = "endpoint_failure_fallback"
            counts["endpoint_failure_fallback"] += 1
            consecutive_endpoint_failures += 1
            recorded_latency = None
            entry_model = ""
            if consecutive_endpoint_failures >= max_consecutive_failures:
                circuit_open = True
                LOGGER.warning(
                    "Evaluation run %d stopped LLM calls after %d consecutive endpoint failures.",
                    run_index,
                    consecutive_endpoint_failures,
                )

        outcome = SampleOutcome(
            sample=sample,
            draft=draft,
            source=source,
            latency_seconds=recorded_latency,
            dropped_unknown_tags=dropped,
            model=entry_model,
            prompt_version=PROMPT_VERSION,
        )
        outcomes.append(outcome)

        # Persist completed model/invalid-reply results immediately; keep outage fallbacks unfinished.
        if (
            checkpoint_state is not None
            and checkpoint_path is not None
            and source in _COMPLETED_SOURCES
        ):
            existing_entries[key] = {
                "run_index": run_index,
                "sample_id": sample.sample_id,
                "draft": draft,
                "source": source,
                "latency_seconds": recorded_latency,
                "dropped_unknown_tags": list(dropped),
                "model": entry_model,
                "prompt_version": PROMPT_VERSION,
                "recorded_at": _now_iso(),
            }
            checkpoint_state["updated_at"] = _now_iso()
            _save_checkpoint(checkpoint_path, checkpoint_state)

    models_used = tuple(
        dict.fromkeys(item.model for item in outcomes if item.model)
    )
    prompt_versions_used = tuple(
        dict.fromkeys(item.prompt_version for item in outcomes if item.prompt_version)
    )

    return (
        SingleRunResult(
            run_index=run_index,
            planned_count=len(samples),
            outcomes=tuple(outcomes),
            unfinished_sample_ids=tuple(unfinished_ids),
            counts=counts,
            stopped_early=circuit_open or halted_reason is not None,
            models_used=models_used,
            prompt_versions_used=prompt_versions_used,
        ),
        halted_reason,
    )


def _score_outcomes(outcomes: Sequence[SampleOutcome]) -> dict[str, Any]:
    """Compute U6.1 tag, exact_match, and needs_review scores over a slice of outcomes."""
    exp_tags = [item.sample.expected_tags for item in outcomes]
    pred_tags = [item.draft["tags"] for item in outcomes]
    exp_review = [item.sample.expected_needs_review for item in outcomes]
    pred_review = [item.draft["needs_review"] for item in outcomes]

    return {
        "tag_scores": tag_scores(exp_tags, pred_tags),
        "exact_match": exact_match(exp_tags, pred_tags),
        "review_scores": review_scores(exp_review, pred_review),
    }


def _compute_run_consistency(
    runs: Sequence[SingleRunResult],
) -> dict[str, Any]:
    """Compute repeated-run consistency across samples evaluated in every complete run."""
    complete_runs = [rr for rr in runs if rr.is_complete]
    if len(complete_runs) < 2:
        return {
            "run_count": len(complete_runs),
            "planned_runs": len(runs),
            "sample_count": 0,
            "unchanged_count": 0,
            "consistency": None,
            "changed_indices": [],
            "changed_ids": [],
            "excluded_ids": [],
            "diffs": [],
            "incomplete_reason": (
                f"Need at least 2 completed runs for cross-run consistency "
                f"({len(complete_runs)} of {len(runs)} complete)."
            ),
        }

    num_samples = len(complete_runs[0].outcomes)
    valid_run_lists: list[list[dict[str, Any]]] = [[] for _ in complete_runs]
    valid_samples: list[LabelledSample] = []
    excluded_ids: list[str] = []

    for idx in range(num_samples):
        sample = complete_runs[0].outcomes[idx].sample
        per_run_items = [run.outcomes[idx] for run in complete_runs]
        if any(item.source in _FALLBACK_SOURCES for item in per_run_items):
            excluded_ids.append(sample.sample_id)
            continue

        valid_samples.append(sample)
        for r_idx, item in enumerate(per_run_items):
            valid_run_lists[r_idx].append(
                {
                    "sample_id": sample.sample_id,
                    "tags": item.draft["tags"],
                    "needs_review": item.draft["needs_review"],
                }
            )

    cons = consistency(valid_run_lists)
    diffs: list[dict[str, Any]] = []
    for idx in cons["changed_indices"]:
        sid = valid_samples[idx].sample_id
        run_states = [
            {
                "run": complete_runs[r].run_index,
                "tags": sorted(valid_run_lists[r][idx]["tags"]),
                "needs_review": valid_run_lists[r][idx]["needs_review"],
            }
            for r in range(len(complete_runs))
        ]
        diffs.append({"sample_id": sid, "runs": run_states})

    return {
        **cons,
        "planned_runs": len(runs),
        "excluded_ids": excluded_ids,
        "diffs": diffs,
        "incomplete_reason": None,
    }


def evaluate_runs(
    samples: Sequence[LabelledSample],
    areas: Mapping[str, Area],
    *,
    offline: bool = False,
    runs: int = 1,
    eval_name: str = DEFAULT_EVAL_FILENAME,
    settings: LLMSettings | None = None,
    chat_fn: ChatFn | None = None,
    max_consecutive_failures: int = MAX_CONSECUTIVE_ENDPOINT_FAILURES,
    clock_fn: Callable[[], float] = time.perf_counter,
    include_offline_baseline: bool = False,
    checkpoint_path: str | Path | None = None,
    checkpoint_dir: str | Path = DEFAULT_CHECKPOINT_DIR,
    use_checkpoint: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Run N evaluation passes with optional checkpoint/resume and aggregate metrics."""
    if runs < 1:
        raise EvalError("--runs must be a positive integer.")
    if resume and offline:
        raise EvalError("--resume is only supported for LLM evaluation.")
    if resume and not use_checkpoint and checkpoint_path is None:
        raise EvalError("--resume requires a checkpoint path.")

    active_settings: LLMSettings | None = None
    active_checkpoint_path: Path | None = None
    checkpoint_state: dict[str, Any] | None = None
    sample_sha256 = _samples_fingerprint(samples)

    if not offline:
        active_settings = load_llm_settings() if settings is None else settings
        if use_checkpoint or resume or checkpoint_path is not None:
            active_checkpoint_path = (
                Path(checkpoint_path)
                if checkpoint_path is not None
                else build_checkpoint_path(
                    eval_name,
                    active_settings.model,
                    PROMPT_VERSION,
                    checkpoint_dir=checkpoint_dir,
                )
            )
            if resume:
                checkpoint_state = _load_checkpoint(
                    active_checkpoint_path,
                    samples=samples,
                    sample_sha256=sample_sha256,
                    target_runs=runs,
                    model=active_settings.model,
                    prompt_version=PROMPT_VERSION,
                )
            else:
                checkpoint_state = {
                    "checkpoint_version": 1,
                    "eval_name": Path(eval_name).name,
                    "mode": "llm",
                    "model": active_settings.model,
                    "prompt_version": PROMPT_VERSION,
                    "base_url": active_settings.base_url.rstrip("/"),
                    "target_runs": runs,
                    "sample_ids": [s.sample_id for s in samples],
                    "sample_sha256": sample_sha256,
                    "status": "incomplete",
                    "stop_reason": "",
                    "started_at": _now_iso(),
                    "updated_at": _now_iso(),
                    "entries": {},
                }
                _save_checkpoint(active_checkpoint_path, checkpoint_state)

    run_results: list[SingleRunResult] = []
    halted_reason: str | None = None
    sample_ids = tuple(s.sample_id for s in samples)

    for run_idx in range(1, runs + 1):
        if halted_reason is not None:
            # Record remaining unstarted runs explicitly as incomplete (0/N), never fabricated.
            run_results.append(
                SingleRunResult(
                    run_index=run_idx,
                    planned_count=len(samples),
                    outcomes=(),
                    unfinished_sample_ids=sample_ids,
                    counts={
                        "total": len(samples),
                        "offline": 0,
                        "llm_fresh": 0,
                        "resumed_from_checkpoint": 0,
                        "cache_hit": 0,
                        "invalid_response_fallback": 0,
                        "endpoint_failure_fallback": 0,
                        "circuit_breaker_fallback": 0,
                    },
                    stopped_early=True,
                    models_used=(),
                    prompt_versions_used=(),
                )
            )
            continue

        rr, run_halt = _execute_one_run(
            samples,
            areas,
            run_index=run_idx,
            offline=offline,
            settings=active_settings,
            chat_fn=chat_fn,
            max_consecutive_failures=max_consecutive_failures,
            clock_fn=clock_fn,
            checkpoint_state=checkpoint_state,
            checkpoint_path=active_checkpoint_path,
            resume=resume,
        )
        run_results.append(rr)
        if run_halt is not None:
            halted_reason = run_halt
        elif rr.stopped_early and not offline:
            halted_reason = (
                f"Run {run_idx} stopped endpoint calls after consecutive failures."
            )

    per_run_summaries: list[dict[str, Any]] = []
    all_evaluated: list[SampleOutcome] = []
    all_excluded: list[tuple[int, SampleOutcome]] = []
    all_latencies: list[float] = []

    aggregate_counts: dict[str, int] = {
        "total_attempts": runs * len(samples),
        "completed_attempts": 0,
        "unfinished_attempts": 0,
        "offline": 0,
        "llm_fresh": 0,
        "resumed_from_checkpoint": 0,
        "cache_hit": 0,
        "invalid_response_fallback": 0,
        "endpoint_failure_fallback": 0,
        "circuit_breaker_fallback": 0,
    }

    for rr in run_results:
        evaluated = rr.evaluated_outcomes
        excluded = rr.excluded_outcomes
        all_evaluated.extend(evaluated)
        for item in excluded:
            all_excluded.append((rr.run_index, item))

        run_latencies = [
            item.latency_seconds
            for item in rr.outcomes
            if item.latency_seconds is not None
        ]
        all_latencies.extend(run_latencies)

        scores = _score_outcomes(evaluated)
        per_run_summaries.append(
            {
                "run_index": rr.run_index,
                "planned_count": rr.planned_count,
                "completed_count": len(rr.outcomes),
                "unfinished_count": len(rr.unfinished_sample_ids),
                "unfinished_sample_ids": list(rr.unfinished_sample_ids),
                "is_complete": rr.is_complete,
                "status": "complete" if rr.is_complete else "incomplete",
                "evaluated_count": len(evaluated),
                "excluded_count": len(excluded),
                "counts": rr.counts,
                "stopped_early": rr.stopped_early,
                "models_used": list(rr.models_used),
                "prompt_versions_used": list(rr.prompt_versions_used),
                "scores": scores,
                "latency": summarise_latencies(run_latencies),
            }
        )

        aggregate_counts["completed_attempts"] += len(rr.outcomes)
        aggregate_counts["unfinished_attempts"] += len(rr.unfinished_sample_ids)
        for key in (
            "offline",
            "llm_fresh",
            "resumed_from_checkpoint",
            "cache_hit",
            "invalid_response_fallback",
            "endpoint_failure_fallback",
            "circuit_breaker_fallback",
        ):
            aggregate_counts[key] += rr.counts.get(key, 0)

    is_complete = halted_reason is None and all(rr.is_complete for rr in run_results)
    if checkpoint_state is not None and active_checkpoint_path is not None:
        checkpoint_state["status"] = "complete" if is_complete else "incomplete"
        checkpoint_state["stop_reason"] = halted_reason or ""
        checkpoint_state["updated_at"] = _now_iso()
        _save_checkpoint(active_checkpoint_path, checkpoint_state)

    overall_scores = _score_outcomes(all_evaluated)
    micro_f1_values = [
        r["scores"]["tag_scores"]["micro"]["f1"]
        for r in per_run_summaries
        if r["is_complete"] and r["scores"]["tag_scores"]["micro"]["f1"] is not None
    ]
    min_micro_f1 = min(micro_f1_values) if micro_f1_values else None
    max_micro_f1 = max(micro_f1_values) if micro_f1_values else None

    consistency_report = (
        _compute_run_consistency(run_results) if runs > 1 else None
    )

    primary_run = run_results[0]
    wrong_tag_cases: list[dict[str, Any]] = []
    review_fp_cases: list[dict[str, Any]] = []
    review_fn_cases: list[dict[str, Any]] = []
    unsupported_tag_cases: list[dict[str, Any]] = []

    seen_unsupported: set[tuple[int, str, tuple[str, ...]]] = set()
    for rr in run_results:
        for item in rr.outcomes:
            if item.dropped_unknown_tags:
                key = (rr.run_index, item.sample.sample_id, item.dropped_unknown_tags)
                if key not in seen_unsupported:
                    seen_unsupported.add(key)
                    unsupported_tag_cases.append(
                        {
                            "run": rr.run_index,
                            "sample_id": item.sample.sample_id,
                            "dropped_tags": list(item.dropped_unknown_tags),
                        }
                    )

    for item in primary_run.evaluated_outcomes:
        exp_set = set(item.sample.expected_tags)
        pred_set = set(item.draft["tags"])
        if exp_set != pred_set:
            wrong_tag_cases.append(
                {
                    "sample_id": item.sample.sample_id,
                    "expected": sorted(exp_set),
                    "predicted": sorted(pred_set),
                    "missed": sorted(exp_set - pred_set),
                    "extra": sorted(pred_set - exp_set),
                }
            )
        if not item.sample.expected_needs_review and item.draft["needs_review"]:
            review_fp_cases.append(
                {
                    "sample_id": item.sample.sample_id,
                    "reasons": list(item.draft["review_reasons"]),
                }
            )
        elif item.sample.expected_needs_review and not item.draft["needs_review"]:
            review_fn_cases.append(
                {
                    "sample_id": item.sample.sample_id,
                    "reasons": list(item.draft["review_reasons"]),
                }
            )

    offline_baseline: dict[str, Any] | None = None
    if not offline and include_offline_baseline:
        offline_baseline = evaluate_runs(
            samples,
            areas,
            offline=True,
            runs=1,
            clock_fn=clock_fn,
            include_offline_baseline=False,
        )

    return {
        "generated_at": _now_iso(),
        "status": "complete" if is_complete else "incomplete",
        "stop_reason": halted_reason or "",
        "halted_by_quota": halted_reason is not None and "quota" in halted_reason.casefold(),
        "mode": "offline" if offline else "llm",
        "model": "" if offline else active_settings.model,  # type: ignore[union-attr]
        "prompt_version": None if offline else PROMPT_VERSION,
        "sample_count": len(samples),
        "runs": runs,
        "checkpoint_path": str(active_checkpoint_path) if active_checkpoint_path else None,
        "resumed": resume,
        "cache_policy": (
            "not used (offline mode)"
            if offline
            else "bypassed (use_cache=False); production var/llm_cache untouched"
        ),
        "aggregate_counts": aggregate_counts,
        "evaluated_drafts": len(all_evaluated),
        "excluded_drafts": len(all_excluded),
        "excluded_details": [
            {
                "run": r_idx,
                "sample_id": item.sample.sample_id,
                "source": item.source,
                "review_reasons": list(item.draft["review_reasons"]),
            }
            for r_idx, item in all_excluded
        ],
        "per_run": per_run_summaries,
        "overall_scores": overall_scores,
        "min_micro_f1": min_micro_f1,
        "max_micro_f1": max_micro_f1,
        "latency": summarise_latencies(all_latencies),
        "consistency": consistency_report,
        "error_analysis": {
            "wrong_tag_cases": wrong_tag_cases,
            "unsupported_tag_cases": unsupported_tag_cases,
            "review_fp_cases": review_fp_cases,
            "review_fn_cases": review_fn_cases,
        },
        "offline_baseline": offline_baseline,
    }


def _pct_or_float(value: float | None, *, digits: int = 3) -> str:
    return format_metric(value, digits=digits)


def render_report(report: Mapping[str, Any]) -> str:
    """Render evaluation data into deterministic Markdown matching `eval.md` requirements."""
    mode = report["mode"]
    is_llm = mode == "llm"
    status = report.get("status", "complete")
    is_incomplete = status != "complete"

    title = (
        "# Brasswork Evaluation Report (LLM)"
        if is_llm
        else "# Brasswork Evaluation Report (Offline Baseline)"
    )

    counts = report["aggregate_counts"]
    overall = report["overall_scores"]
    tag_summary = overall["tag_scores"]
    rev = overall["review_scores"]
    lat = report["latency"]
    errors = report["error_analysis"]

    lines: list[str] = [title, ""]
    if is_incomplete:
        stop_note = report.get("stop_reason") or "Stopped before finishing all runs"
        lines.extend(
            [
                f"> **INCOMPLETE EVALUATION ({counts['completed_attempts']}/{counts['total_attempts']} attempts completed):** "
                f"{stop_note}. Missing combinations ({counts['unfinished_attempts']}) were NOT run and are excluded rather than fabricated.",
                "",
            ]
        )

    sec = 1
    lines.extend(
        [
            f"## {sec}. Run Metadata",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| Status | `{status.upper()}` |",
            f"| Generated at | `{report['generated_at']}` |",
            f"| Mode | `{mode}` |",
            f"| Model | `{report['model'] or 'n/a (offline keyword drafter)'}` |",
            f"| Prompt version | `{report['prompt_version'] or 'n/a'}` |",
            f"| Labelled samples | {report['sample_count']} |",
            f"| Planned runs | {report['runs']} |",
            f"| Cache policy | {report['cache_policy']} |",
            f"| Checkpoint file | `{report.get('checkpoint_path') or 'none'}` |",
            f"| Resumed run | `{report.get('resumed', False)}` |",
            "| Latency methodology | `time.perf_counter()` per individual uncached draft; fresh model/offline calls only (fallbacks/cache hits excluded) |",
            "",
        ]
    )

    sec += 1
    lines.extend(
        [
            f"## {sec}. Draft Source & Fallback Accounting",
            "",
            "| Metric | Count |",
            "|---|---|",
            f"| Planned draft attempts (`runs * samples`) | {counts['total_attempts']} |",
            f"| Completed attempts | {counts.get('completed_attempts', counts['total_attempts'])} |",
            f"| Unfinished attempts | {counts.get('unfinished_attempts', 0)} |",
            f"| Evaluated drafts (included in metrics) | {report['evaluated_drafts']} |",
            f"| Excluded fallback drafts | {report['excluded_drafts']} |",
            f"| Fresh LLM drafts (`llm_fresh`) | {counts['llm_fresh']} |",
            f"| Preserved via checkpoint resume | {counts.get('resumed_from_checkpoint', 0)} |",
            f"| Offline mode drafts (`offline`) | {counts['offline']} |",
            f"| Production cache hits (`cache_hit`) | {counts['cache_hit']} |",
            f"| Invalid-response fallbacks | {counts['invalid_response_fallback']} |",
            f"| Endpoint-failure fallbacks | {counts['endpoint_failure_fallback']} |",
            f"| Circuit-breaker fallbacks (stopped early) | {counts['circuit_breaker_fallback']} |",
            "",
        ]
    )

    if report["excluded_details"]:
        lines.extend(
            [
                "### Excluded Fallback Samples",
                "",
                "| Run | Sample ID | Fallback Type | Review Reasons |",
                "|---|---|---|---|",
            ]
        )
        for item in report["excluded_details"]:
            reasons = "; ".join(item["review_reasons"]) or "none"
            lines.append(
                f"| {item['run']} | {item['sample_id']} | `{item['source']}` | {reasons} |"
            )
        lines.append("")

    macro = tag_summary["macro"]
    micro = tag_summary["micro"]
    defined = macro["defined_counts"]

    sec += 1
    lines.extend(
        [
            f"## {sec}. Aggregate Tag Metrics",
            "",
            f"*Evaluated across {tag_summary['sample_count']} actual non-fallback draft observations (exact set matching). Macro averages exclude undefined (`n/a`) tags.*",
            "",
            "| Metric | Precision | Recall | F1 | Notes |",
            "|---|---|---|---|---|",
            (
                f"| Micro | {_pct_or_float(micro['precision'])} | "
                f"{_pct_or_float(micro['recall'])} | {_pct_or_float(micro['f1'])} | "
                f"TP={micro['tp']}, FP={micro['fp']}, FN={micro['fn']} |"
            ),
            (
                f"| Macro | {_pct_or_float(macro['precision'])} | "
                f"{_pct_or_float(macro['recall'])} | {_pct_or_float(macro['f1'])} | "
                f"Defined tags: P={defined['precision']}/{len(TAGS)}, "
                f"R={defined['recall']}/{len(TAGS)}, F1={defined['f1']}/{len(TAGS)} |"
            ),
            f"| Exact tag match | — | — | {_pct_or_float(overall['exact_match'])} | Identical tag sets (`set(expected) == set(predicted)`) |",
            "",
        ]
    )

    if report["runs"] > 1:
        lines.extend(
            [
                f"- **Complete-run Micro F1 range:** min `{_pct_or_float(report['min_micro_f1'])}`, max `{_pct_or_float(report['max_micro_f1'])}`",
                "",
                "### Per-Run Summary",
                "",
                "| Run | Status | Model / Prompt | Evaluated | Excluded | Micro P | Micro R | Micro F1 | Exact Match | needs_review Recall | Mean Latency (s) |",
                "|---|---|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for rr in report["per_run"]:
            rs = rr["scores"]
            rm = rs["tag_scores"]["micro"]
            rrev = rs["review_scores"]
            rlat = rr["latency"]
            prov_model = ", ".join(rr.get("models_used") or []) or "n/a"
            prov_prompt = ", ".join(rr.get("prompt_versions_used") or []) or "n/a"
            status_cell = f"`{rr['status'].upper()}` ({rr['completed_count']}/{rr['planned_count']})"
            lines.append(
                f"| {rr['run_index']} | {status_cell} | `{prov_model}` / `v{prov_prompt}` | "
                f"{rr['evaluated_count']} | {rr['excluded_count']} | "
                f"{_pct_or_float(rm['precision'])} | {_pct_or_float(rm['recall'])} | {_pct_or_float(rm['f1'])} | "
                f"{_pct_or_float(rs['exact_match'])} | {_pct_or_float(rrev['recall'])} | "
                f"{_pct_or_float(rlat['mean'])} |"
            )
        lines.append("")

    sec += 1
    lines.extend(
        [
            f"## {sec}. Per-Tag Breakdown",
            "",
            "| Tag | Support | TP | FP | FN | Precision | Recall | F1 |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for tag in TAGS:
        row = tag_summary["per_tag"][tag]
        lines.append(
            f"| `{tag}` | {row['support']} | {row['tp']} | {row['fp']} | {row['fn']} | "
            f"{_pct_or_float(row['precision'])} | {_pct_or_float(row['recall'])} | {_pct_or_float(row['f1'])} |"
        )
    lines.append("")

    sec += 1
    lines.extend(
        [
            f"## {sec}. `needs_review` Classification (`positive class = True`)",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Evaluated observations | {rev['sample_count']} |",
            f"| Confusion counts | TP={rev['tp']}, FP={rev['fp']}, TN={rev['tn']}, FN={rev['fn']} |",
            f"| Accuracy | {_pct_or_float(rev['accuracy'])} |",
            f"| Precision | {_pct_or_float(rev['precision'])} |",
            f"| Recall | {_pct_or_float(rev['recall'])} |",
            "",
        ]
    )

    sec += 1
    lines.extend(
        [
            f"## {sec}. Latency Summary (Fresh Uncached Calls Only)",
            "",
            "| Stat | Value |",
            "|---|---|",
            f"| Timed drafts | {lat['count']} |",
            f"| Mean (s) | {_pct_or_float(lat['mean'])} |",
            f"| Median (s) | {_pct_or_float(lat['median'])} |",
            f"| Max (s) | {_pct_or_float(lat['max'])} |",
            "",
        ]
    )

    cons = report["consistency"]
    if cons is not None:
        sec += 1
        lines.extend([f"## {sec}. Repeated-Run Consistency", ""])
        if cons.get("incomplete_reason"):
            lines.extend([f"- {cons['incomplete_reason']}", ""])
        else:
            lines.extend(
                [
                    f"- **Complete runs compared:** {cons['run_count']}",
                    f"- **Samples consistent across complete runs:** {cons['unchanged_count']}/{cons['sample_count']} (`{_pct_or_float(cons['consistency'])}`)",
                ]
            )
            if cons["excluded_ids"]:
                lines.append(
                    f"- **Excluded due to fallback in >= 1 run:** {', '.join(cons['excluded_ids'])}"
                )
            lines.append("")
            if cons["diffs"]:
                lines.extend(
                    [
                        "| Sample ID | "
                        + " | ".join(
                            f"Run {r}" for r in range(1, cons["run_count"] + 1)
                        )
                        + " |",
                        "|---|" + "|".join("---" for _ in range(cons["run_count"])) + "|",
                    ]
                )
                for diff in cons["diffs"]:
                    cells = [
                        f"tags={r['tags']}, review={r['needs_review']}"
                        for r in diff["runs"]
                    ]
                    lines.append(f"| {diff['sample_id']} | " + " | ".join(cells) + " |")
                lines.append("")
            else:
                lines.extend(
                    [
                        "All evaluated samples produced identical tag sets and `needs_review` flags across all complete runs.",
                        "",
                    ]
                )

    sec += 1
    lines.extend(
        [
            f"## {sec}. Qualitative Error Analysis (Run 1 Evaluated Samples)",
            "",
            "### Wrong / Missed Tag Cases",
            "",
        ]
    )
    if errors["wrong_tag_cases"]:
        lines.extend(
            [
                "| Sample ID | Expected Tags | Predicted Tags | Missed | Incorrect Extra |",
                "|---|---|---|---|---|",
            ]
        )
        for case in errors["wrong_tag_cases"]:
            lines.append(
                f"| {case['sample_id']} | {', '.join(case['expected']) or 'none'} | "
                f"{', '.join(case['predicted']) or 'none'} | "
                f"{', '.join(case['missed']) or '—'} | "
                f"{', '.join(case['extra']) or '—'} |"
            )
        lines.append("")
    else:
        lines.extend(["None — all evaluated Run 1 tag sets matched ground truth.", ""])

    lines.extend(["### Unsupported Predicted Tags (Dropped by Schema Validator)", ""])
    if errors["unsupported_tag_cases"]:
        for case in errors["unsupported_tag_cases"]:
            lines.append(
                f"- Run {case['run']} `{case['sample_id']}`: dropped {', '.join(case['dropped_tags'])}"
            )
        lines.append("")
    else:
        lines.extend(["None observed across evaluated runs.", ""])

    lines.extend(["### `needs_review` False Positives and False Negatives (Run 1)", ""])
    if errors["review_fp_cases"] or errors["review_fn_cases"]:
        for case in errors["review_fp_cases"]:
            reasons = "; ".join(case["reasons"]) or "model flagged"
            lines.append(f"- **FP** `{case['sample_id']}`: {reasons}")
        for case in errors["review_fn_cases"]:
            reasons = "; ".join(case["reasons"]) or "no triggers fired"
            lines.append(f"- **FN** `{case['sample_id']}`: {reasons}")
        lines.append("")
    else:
        lines.extend(["None — 0 false positives and 0 false negatives on Run 1.", ""])

    baseline = report.get("offline_baseline")
    if isinstance(baseline, Mapping):
        sec += 1
        b_scores = baseline["overall_scores"]
        b_micro = b_scores["tag_scores"]["micro"]
        b_macro = b_scores["tag_scores"]["macro"]
        b_rev = b_scores["review_scores"]
        b_lat = baseline["latency"]
        lines.extend(
            [
                f"## {sec}. Comparison: LLM vs. Offline Baseline",
                "",
                "| Metric | LLM (Aggregate over evaluated items) | Offline Baseline (1 run) |",
                "|---|---|---|",
                f"| Evaluated observations | {report['evaluated_drafts']} ({report['excluded_drafts']} excluded) | {baseline['evaluated_drafts']} (0 excluded) |",
                f"| Micro Precision | {_pct_or_float(micro['precision'])} | {_pct_or_float(b_micro['precision'])} |",
                f"| Micro Recall | {_pct_or_float(micro['recall'])} | {_pct_or_float(b_micro['recall'])} |",
                f"| Micro F1 | {_pct_or_float(micro['f1'])} | {_pct_or_float(b_micro['f1'])} |",
                f"| Macro F1 | {_pct_or_float(macro['f1'])} | {_pct_or_float(b_macro['f1'])} |",
                f"| Exact tag match | {_pct_or_float(overall['exact_match'])} | {_pct_or_float(b_scores['exact_match'])} |",
                f"| `needs_review` Accuracy | {_pct_or_float(rev['accuracy'])} | {_pct_or_float(b_rev['accuracy'])} |",
                f"| `needs_review` Precision | {_pct_or_float(rev['precision'])} | {_pct_or_float(b_rev['precision'])} |",
                f"| `needs_review` Recall | {_pct_or_float(rev['recall'])} | {_pct_or_float(b_rev['recall'])} |",
                f"| Mean latency (s) | {_pct_or_float(lat['mean'])} | {_pct_or_float(b_lat['mean'])} |",
                "",
            ]
        )

    lines.extend(
        [
            "## Limits and Methodology Notes",
            "",
            "- `labelled_sample.jsonl` contains 30 items with zero actual positives for `laser_cutting`, so `laser_cutting` recall/F1 are `n/a` and excluded from macro averages.",
            "- Offline keyword rules overlap heavily with wording in this 30-item sample and can generalize worse on unseen phrasing; LLM metrics exclude any offline fallback drafts.",
            "",
        ]
    )

    return "\n".join(lines)


def run_evaluation(
    input_dir: str | Path = DEFAULT_INPUT_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    offline: bool = False,
    runs: int | None = None,
    eval_name: str = DEFAULT_EVAL_FILENAME,
    settings: LLMSettings | None = None,
    chat_fn: ChatFn | None = None,
    max_consecutive_failures: int = MAX_CONSECUTIVE_ENDPOINT_FAILURES,
    clock_fn: Callable[[], float] = time.perf_counter,
    checkpoint_path: str | Path | None = None,
    checkpoint_dir: str | Path = DEFAULT_CHECKPOINT_DIR,
    use_checkpoint: bool = True,
    resume: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Load labelled sample + areas, run evaluation, and atomically write Markdown report."""
    resolved_input = Path(input_dir).resolve()
    resolved_output = Path(output_dir).resolve()

    if not resolved_input.is_dir():
        raise EvalError(f"Input directory does not exist: {resolved_input}")

    clean_eval_name = Path(eval_name).name
    if not clean_eval_name or clean_eval_name != eval_name:
        raise EvalError(
            f"--eval-name must be a plain filename inside --output, got {eval_name!r}."
        )

    effective_runs = (1 if offline else 3) if runs is None else runs
    if effective_runs < 1:
        raise EvalError("--runs must be at least 1.")

    areas, _as_of, _slot_tz = load_areas(resolved_input / "areas.json")
    samples = load_labelled_sample(resolved_input / "labelled_sample.jsonl")

    report_data = evaluate_runs(
        samples,
        areas,
        offline=offline,
        runs=effective_runs,
        eval_name=clean_eval_name,
        settings=settings,
        chat_fn=chat_fn,
        max_consecutive_failures=max_consecutive_failures,
        clock_fn=clock_fn,
        include_offline_baseline=not offline,
        checkpoint_path=checkpoint_path,
        checkpoint_dir=checkpoint_dir,
        use_checkpoint=use_checkpoint and not offline,
        resume=resume,
    )
    markdown = render_report(report_data)

    target_path = resolved_output / clean_eval_name
    _write_text_atomic(target_path, lambda handle: handle.write(markdown))
    return target_path, report_data


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brasswork.evaluate",
        description="Evaluate Brasswork LLM or offline drafting against labelled_sample.jsonl.",
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT_DIR),
        help="Input directory containing labelled_sample.jsonl and areas.json (default: data).",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output directory where the evaluation Markdown report is written (default: output).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Evaluate deterministic offline drafting without network or LLM credentials.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=None,
        help="Number of repeated runs (defaults to 3 in LLM mode, 1 in offline mode).",
    )
    parser.add_argument(
        "--eval-name",
        default=DEFAULT_EVAL_FILENAME,
        help="Output Markdown filename inside --output (default: eval.md; e.g. eval_offline.md).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an incomplete LLM evaluation from its saved checkpoint under var/eval_checkpoints/.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional explicit checkpoint JSON path (overrides default under var/eval_checkpoints/).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for `python -m brasswork.evaluate`."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        out_path, report = run_evaluation(
            args.input,
            args.output,
            offline=args.offline,
            runs=args.runs,
            eval_name=args.eval_name,
            checkpoint_path=args.checkpoint,
            resume=args.resume,
        )
    except (
        EvalError,
        ConfigError,
        DrafterError,
        IngestError,
        LLMError,
        FileNotFoundError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    micro = report["overall_scores"]["tag_scores"]["micro"]
    counts = report["aggregate_counts"]
    summary_line = (
        f"Evaluation {report['status']} ({report['mode']}): "
        f"wrote {out_path} | "
        f"completed={counts.get('completed_attempts', counts['total_attempts'])}/{counts['total_attempts']} | "
        f"evaluated={report['evaluated_drafts']} | "
        f"excluded_fallbacks={report['excluded_drafts']} | "
        f"micro_f1={format_metric(micro['f1'])} | "
        f"exact_match={format_metric(report['overall_scores']['exact_match'])}"
    )

    if report["status"] != "complete":
        print(summary_line, file=sys.stderr)
        ckpt = report.get("checkpoint_path")
        if ckpt:
            print(
                f"Checkpoint saved: {ckpt}\n"
                f"Resume with: python -m brasswork.evaluate --input {args.input} "
                f"--output {args.output} --runs {report['runs']} "
                f"--eval-name {args.eval_name} --resume",
                file=sys.stderr,
            )
        return 1

    print(summary_line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
