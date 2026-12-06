"""Command-line entry point for `python -m brasswork`."""

import argparse
from collections.abc import Sequence
import logging
import sys

from brasswork.config import ConfigError
from brasswork.drafter import DrafterError
from brasswork.ingest import IngestError
from brasswork.llm_client import LLMError
from brasswork.pipeline import PipelineError, run_with_stats


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brasswork",
        description="Brasswork Makerspace application triage pipeline.",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input directory containing applications.jsonl and areas.json.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output directory where rejected.csv, superseded.csv, rule_checks.csv, and drafts.jsonl are written.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run in offline mode using deterministic keyword drafting (no network or API key).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N current applications.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and run the Brasswork pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        summary, stats = run_with_stats(
            args.input,
            args.output,
            offline=args.offline,
            limit=args.limit,
            progress=not args.offline,
        )
    except (
        PipelineError,
        DrafterError,
        ConfigError,
        LLMError,
        IngestError,
        FileNotFoundError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.offline:
        print(
            "Brasswork offline run complete: "
            f"valid={summary['valid_applications']}, "
            f"rejected={summary['rejected']}, "
            f"superseded={summary['superseded']}, "
            f"current={summary['current']}, "
            f"rule_checks={summary['rule_checks']}, "
            f"drafts={summary['drafts']}, "
            f"needs_review={summary['needs_review']}"
        )
    else:
        print(
            "Brasswork LLM run complete: "
            f"valid={summary['valid_applications']}, "
            f"rejected={summary['rejected']}, "
            f"superseded={summary['superseded']}, "
            f"current={summary['current']}, "
            f"rule_checks={summary['rule_checks']}, "
            f"processed={stats.total}, "
            f"drafts={summary['drafts']}, "
            f"llm_drafts={stats.llm_drafts} "
            f"(fresh={stats.llm_fresh}, cache_hits={stats.cache_hits}), "
            f"offline_fallbacks={stats.offline_fallbacks} "
            f"(invalid_response={stats.invalid_response_fallbacks}, "
            f"endpoint_error={stats.endpoint_failure_fallbacks}, "
            f"stopped_early_skipped={stats.circuit_breaker_fallbacks}), "
            f"endpoint_failures={stats.endpoint_failures}, "
            f"stopped_early={stats.stopped_early}, "
            f"needs_review={summary['needs_review']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())