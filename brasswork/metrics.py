"""Pure evaluation metrics for Brasswork tag, needs_review, and run-consistency scoring."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from brasswork.models import TAGS


class MetricsError(ValueError):
    """Raised when evaluation inputs are malformed or incompatible."""


def _safe_div(numerator: float, denominator: float) -> float | None:
    """Return numerator / denominator, or None when denominator is zero (undefined / n/a)."""
    if denominator == 0:
        return None
    return numerator / denominator


def format_metric(value: float | None, *, digits: int = 3) -> str:
    """Format a metric float for display, rendering None as 'n/a'."""
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _normalise_labels(labels: Sequence[str] | None) -> tuple[str, ...] | None:
    """Validate an explicit label vocabulary, preserving order and rejecting blanks/dups."""
    if labels is None:
        return None
    if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence):
        raise MetricsError("labels must be a sequence of non-empty tag strings.")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in labels:
        if not isinstance(item, str) or not item.strip():
            raise MetricsError("Each label in labels must be a non-empty string.")
        tag = item.strip()
        if tag in seen:
            raise MetricsError(f"Duplicate label in labels: '{tag}'.")
        seen.add(tag)
        cleaned.append(tag)
    return tuple(cleaned)


def _validate_sequence(name: str, items: Any) -> Sequence[Any]:
    """Ensure inputs are real sequences rather than bare strings, bytes, or mappings."""
    if isinstance(items, (str, bytes, Mapping)) or not isinstance(items, Sequence):
        raise MetricsError(f"{name} must be a sequence, got {type(items).__name__}.")
    return items


def _normalise_tag_set(
    sample_tags: Any,
    *,
    role: str,
    index: int,
    allowed_set: frozenset[str] | None,
) -> frozenset[str]:
    """Validate and deduplicate one sample's tags into a frozenset."""
    if isinstance(sample_tags, (str, bytes, Mapping)) or not isinstance(
        sample_tags, Iterable
    ):
        raise MetricsError(
            f"{role}[{index}] must be a tag collection (for example list[str]), "
            f"got {type(sample_tags).__name__}."
        )
    tags: set[str] = set()
    for raw_tag in sample_tags:
        if not isinstance(raw_tag, str) or not raw_tag.strip():
            raise MetricsError(
                f"{role}[{index}] contains invalid tag {raw_tag!r}; expected non-empty str."
            )
        tag = raw_tag.strip()
        if allowed_set is not None and tag not in allowed_set:
            raise MetricsError(
                f"{role}[{index}] contains unknown tag '{tag}' not in allowed labels."
            )
        tags.add(tag)
    return frozenset(tags)


def _normalise_tag_pairs(
    expected: Sequence[Iterable[str]],
    predicted: Sequence[Iterable[str]],
    *,
    allowed_set: frozenset[str] | None,
) -> tuple[list[frozenset[str]], list[frozenset[str]]]:
    """Validate aligned expected/predicted tag collections."""
    exp_seq = _validate_sequence("expected", expected)
    pred_seq = _validate_sequence("predicted", predicted)
    if len(exp_seq) != len(pred_seq):
        raise MetricsError(
            f"Length mismatch: expected has {len(exp_seq)} items, "
            f"predicted has {len(pred_seq)}."
        )

    exp_sets = [
        _normalise_tag_set(item, role="expected", index=i, allowed_set=allowed_set)
        for i, item in enumerate(exp_seq)
    ]
    pred_sets = [
        _normalise_tag_set(item, role="predicted", index=i, allowed_set=allowed_set)
        for i, item in enumerate(pred_seq)
    ]
    return exp_sets, pred_sets


def _prf_from_counts(tp: int, fp: int, fn: int) -> dict[str, int | float | None]:
    """Compute precision, recall, and F1 from TP/FP/FN counts, using None for 0/0."""
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    if precision is None or recall is None:
        f1: float | None = None
    elif (2 * tp + fp + fn) == 0:
        f1 = None
    else:
        f1 = (2.0 * tp) / (2 * tp + fp + fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _mean_defined(values: Iterable[float | None]) -> tuple[float | None, int]:
    """Average non-None metric values, returning (mean_or_None, defined_count)."""
    defined = [v for v in values if v is not None]
    if not defined:
        return None, 0
    return sum(defined) / len(defined), len(defined)


def tag_scores(
    expected: Sequence[Iterable[str]],
    predicted: Sequence[Iterable[str]],
    *,
    labels: Sequence[str] = TAGS,
) -> dict[str, Any]:
    """Compute per-tag, micro, and macro precision, recall, and F1 with exact matching.

    Undefined denominators return `None` (rendered as `'n/a'` in reports). Macro
    averages exclude tags whose metric is `None` rather than substituting `0.0`.
    """
    vocab = _normalise_labels(labels)
    if vocab is None or not vocab:
        raise MetricsError("labels must be a non-empty sequence of tag names.")

    allowed_set = frozenset(vocab)
    exp_sets, pred_sets = _normalise_tag_pairs(
        expected, predicted, allowed_set=allowed_set
    )

    per_tag: dict[str, dict[str, int | float | None]] = {}
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for tag in vocab:
        tp = sum(1 for e, p in zip(exp_sets, pred_sets) if tag in e and tag in p)
        fp = sum(1 for e, p in zip(exp_sets, pred_sets) if tag not in e and tag in p)
        fn = sum(1 for e, p in zip(exp_sets, pred_sets) if tag in e and tag not in p)
        support = tp + fn

        metrics = _prf_from_counts(tp, fp, fn)
        metrics["support"] = support
        per_tag[tag] = metrics

        total_tp += tp
        total_fp += fp
        total_fn += fn

    micro = _prf_from_counts(total_tp, total_fp, total_fn)

    macro_precision, p_count = _mean_defined(
        per_tag[t]["precision"] for t in vocab  # type: ignore[arg-type]
    )
    macro_recall, r_count = _mean_defined(
        per_tag[t]["recall"] for t in vocab  # type: ignore[arg-type]
    )
    macro_f1, f1_count = _mean_defined(
        per_tag[t]["f1"] for t in vocab  # type: ignore[arg-type]
    )

    return {
        "sample_count": len(exp_sets),
        "per_tag": per_tag,
        "micro": micro,
        "macro": {
            "precision": macro_precision,
            "recall": macro_recall,
            "f1": macro_f1,
            "defined_counts": {
                "precision": p_count,
                "recall": r_count,
                "f1": f1_count,
            },
        },
    }


def exact_match(
    expected: Sequence[Iterable[str]],
    predicted: Sequence[Iterable[str]],
    *,
    labels: Sequence[str] | None = TAGS,
) -> float | None:
    """Return the fraction of samples with identical expected and predicted tag sets."""
    vocab = _normalise_labels(labels)
    allowed_set = frozenset(vocab) if vocab is not None else None
    exp_sets, pred_sets = _normalise_tag_pairs(
        expected, predicted, allowed_set=allowed_set
    )
    if not exp_sets:
        return None
    matches = sum(1 for e, p in zip(exp_sets, pred_sets) if e == p)
    return matches / len(exp_sets)


def _require_bool(value: Any, *, role: str, index: int) -> bool:
    """Validate that a binary needs_review flag is a strict Python bool."""
    if not isinstance(value, bool):
        raise MetricsError(
            f"{role}[{index}] must be a bool, got {type(value).__name__} ({value!r})."
        )
    return value


def review_scores(
    expected: Sequence[bool],
    predicted: Sequence[bool],
) -> dict[str, int | float | None]:
    """Compute binary classification metrics for `needs_review` (positive class = True)."""
    exp_seq = _validate_sequence("expected", expected)
    pred_seq = _validate_sequence("predicted", predicted)
    if len(exp_seq) != len(pred_seq):
        raise MetricsError(
            f"Length mismatch: expected has {len(exp_seq)} items, "
            f"predicted has {len(pred_seq)}."
        )

    tp = 0
    fp = 0
    tn = 0
    fn = 0

    for i, (raw_exp, raw_pred) in enumerate(zip(exp_seq, pred_seq)):
        exp_flag = _require_bool(raw_exp, role="expected", index=i)
        pred_flag = _require_bool(raw_pred, role="predicted", index=i)
        if exp_flag and pred_flag:
            tp += 1
        elif not exp_flag and pred_flag:
            fp += 1
        elif not exp_flag and not pred_flag:
            tn += 1
        else:
            fn += 1

    total = len(exp_seq)
    return {
        "sample_count": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": _safe_div(tp + tn, total),
        "precision": _safe_div(tp, tp + fp),
        "recall": _safe_div(tp, tp + fn),
    }


def _extract_run_signature(
    entry: Any,
    *,
    run_index: int,
    sample_index: int,
    allowed_set: frozenset[str] | None,
) -> tuple[frozenset[str], bool, str | None]:
    """Normalize one sample result from a run into (tag_set, needs_review, optional_id)."""
    if isinstance(entry, Mapping):
        if "tags" not in entry or "needs_review" not in entry:
            raise MetricsError(
                f"runs[{run_index}][{sample_index}] dict must contain 'tags' and 'needs_review'."
            )
        raw_tags = entry["tags"]
        raw_flag = entry["needs_review"]
        sample_id = entry.get("sample_id") or entry.get("application_id")
        clean_id = str(sample_id) if sample_id is not None else None
    elif (
        isinstance(entry, tuple)
        and len(entry) == 2
    ):
        raw_tags, raw_flag = entry
        clean_id = None
    else:
        raise MetricsError(
            f"runs[{run_index}][{sample_index}] must be a draft mapping or (tags, needs_review) tuple."
        )

    tags = _normalise_tag_set(
        raw_tags,
        role=f"runs[{run_index}].tags",
        index=sample_index,
        allowed_set=allowed_set,
    )
    flag = _require_bool(
        raw_flag,
        role=f"runs[{run_index}].needs_review",
        index=sample_index,
    )
    return tags, flag, clean_id


def consistency(
    runs: Sequence[Sequence[Mapping[str, Any] | tuple[Iterable[str], bool]]],
    *,
    labels: Sequence[str] | None = TAGS,
) -> dict[str, Any]:
    """Measure agreement of `(tag_set, needs_review)` across N repeated runs."""
    run_seq = _validate_sequence("runs", runs)
    if not run_seq:
        raise MetricsError("runs must contain at least one run.")

    vocab = _normalise_labels(labels)
    allowed_set = frozenset(vocab) if vocab is not None else None

    validated_runs: list[Sequence[Any]] = [
        _validate_sequence(f"runs[{r}]", run) for r, run in enumerate(run_seq)
    ]
    sample_count = len(validated_runs[0])
    for r, run in enumerate(validated_runs[1:], start=1):
        if len(run) != sample_count:
            raise MetricsError(
                f"Run length mismatch: runs[0] has {sample_count} samples, "
                f"runs[{r}] has {len(run)}."
            )

    unchanged_count = 0
    changed_indices: list[int] = []
    changed_ids: list[str] = []

    for idx in range(sample_count):
        signatures: list[tuple[frozenset[str], bool]] = []
        observed_id: str | None = None
        for r, run in enumerate(validated_runs):
            tags, flag, sample_id = _extract_run_signature(
                run[idx],
                run_index=r,
                sample_index=idx,
                allowed_set=allowed_set,
            )
            signatures.append((tags, flag))
            if observed_id is None and sample_id is not None:
                observed_id = sample_id

        if len(set(signatures)) == 1:
            unchanged_count += 1
        else:
            changed_indices.append(idx)
            if observed_id is not None:
                changed_ids.append(observed_id)

    return {
        "run_count": len(validated_runs),
        "sample_count": sample_count,
        "unchanged_count": unchanged_count,
        "consistency": _safe_div(unchanged_count, sample_count),
        "changed_indices": changed_indices,
        "changed_ids": changed_ids,
    }
