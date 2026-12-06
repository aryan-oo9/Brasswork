"""End-to-end Brasswork triage pipeline orchestration."""

import logging
import os
from pathlib import Path

from brasswork.config import LLMSettings, load_llm_settings
from brasswork.drafter import (
    MAX_CONSECUTIVE_ENDPOINT_FAILURES,
    ChatFn,
    DraftStats,
    LLMCache,
    draft_applications,
)
from brasswork.identity import resolve
from brasswork.ingest import load_areas, read_applications
from brasswork.models import RuleResult
from brasswork.rules import check_application
from brasswork.writers import (
    write_drafts,
    write_rejected,
    write_rule_checks,
    write_superseded,
)

LOGGER = logging.getLogger(__name__)


class PipelineError(ValueError):
    """Raised when pipeline arguments, paths, or mode are invalid."""


def run_with_stats(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    offline: bool = False,
    limit: int | None = None,
    use_cache: bool = True,
    cache_dir: str | Path | None = None,
    settings: LLMSettings | None = None,
    chat_fn: ChatFn | None = None,
    max_consecutive_failures: int = MAX_CONSECUTIVE_ENDPOINT_FAILURES,
    progress: bool = False,
) -> tuple[dict[str, int], DraftStats]:
    """Run the full triage pipeline, write deliverables, and return summary + draft stats."""
    if limit is not None and limit <= 0:
        raise PipelineError("--limit must be a positive integer.")

    resolved_input = Path(input_dir).resolve()
    resolved_output = Path(output_dir).resolve()

    if not resolved_input.is_dir():
        raise PipelineError(f"Input directory does not exist: {resolved_input}")

    if os.path.normcase(str(resolved_input)) == os.path.normcase(str(resolved_output)):
        raise PipelineError(
            "Output directory must not be the same as input directory: "
            f"{resolved_output}"
        )

    active_settings: LLMSettings | None = None
    active_cache: LLMCache | None = None
    if not offline:
        active_settings = load_llm_settings() if settings is None else settings
        if use_cache:
            active_cache = (
                LLMCache() if cache_dir is None else LLMCache(cache_dir)
            )

    apps_path = resolved_input / "applications.jsonl"
    areas_path = resolved_input / "areas.json"

    areas, as_of, slot_timezone = load_areas(areas_path)
    applications, rejects = read_applications(apps_path)
    current, superseded, possible_duplicates = resolve(applications)

    selected_current = current if limit is None else current[:limit]

    rule_results: list[RuleResult] = []
    for app in selected_current:
        rule_results.extend(check_application(app, areas, as_of, slot_timezone))

    drafts, draft_stats = draft_applications(
        selected_current,
        areas,
        offline=offline,
        settings=active_settings,
        cache=active_cache,
        use_cache=use_cache,
        chat_fn=chat_fn,
        as_of=as_of,
        possible_duplicates=possible_duplicates,
        max_consecutive_failures=max_consecutive_failures,
        progress=progress,
    )

    resolved_output.mkdir(parents=True, exist_ok=True)
    write_rejected(resolved_output / "rejected.csv", rejects)
    write_superseded(resolved_output / "superseded.csv", superseded)
    write_rule_checks(resolved_output / "rule_checks.csv", rule_results)
    write_drafts(resolved_output / "drafts.jsonl", drafts)

    needs_review_count = sum(1 for draft in drafts if draft["needs_review"])
    summary = {
        "valid_applications": len(applications),
        "rejected": len(rejects),
        "superseded": len(superseded),
        "current": len(current),
        "rule_checks": len(rule_results),
        "drafts": len(drafts),
        "needs_review": needs_review_count,
    }
    mode_label = "offline" if offline else "llm"
    LOGGER.info(
        "Pipeline finished (%s): valid=%d rejected=%d superseded=%d "
        "current=%d rule_checks=%d drafts=%d needs_review=%d "
        "llm_fresh=%d cache_hits=%d offline_fallbacks=%d "
        "invalid_fallbacks=%d endpoint_failures=%d stopped_early=%s",
        mode_label,
        summary["valid_applications"],
        summary["rejected"],
        summary["superseded"],
        summary["current"],
        summary["rule_checks"],
        summary["drafts"],
        summary["needs_review"],
        draft_stats.llm_fresh,
        draft_stats.cache_hits,
        draft_stats.offline_fallbacks,
        draft_stats.invalid_response_fallbacks,
        draft_stats.endpoint_failures,
        draft_stats.stopped_early,
    )
    return summary, draft_stats


def run(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    offline: bool = False,
    limit: int | None = None,
    use_cache: bool = True,
    cache_dir: str | Path | None = None,
    settings: LLMSettings | None = None,
    chat_fn: ChatFn | None = None,
    max_consecutive_failures: int = MAX_CONSECUTIVE_ENDPOINT_FAILURES,
    progress: bool = False,
) -> dict[str, int]:
    """Run the full triage pipeline and write the four output deliverables."""
    summary, _stats = run_with_stats(
        input_dir,
        output_dir,
        offline=offline,
        limit=limit,
        use_cache=use_cache,
        cache_dir=cache_dir,
        settings=settings,
        chat_fn=chat_fn,
        max_consecutive_failures=max_consecutive_failures,
        progress=progress,
    )
    return summary