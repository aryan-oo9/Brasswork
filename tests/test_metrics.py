"""Unit tests for U6.1 evaluation metrics (`brasswork.metrics`)."""

from fractions import Fraction
import json
from pathlib import Path

import pytest

from brasswork.metrics import (
    MetricsError,
    consistency,
    exact_match,
    format_metric,
    review_scores,
    tag_scores,
)
from brasswork.models import TAGS

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_hand_calculated_three_sample_tag_metrics_micro_vs_macro_and_exact_match() -> None:
    """Verify exact hand-derived precision, recall, F1, micro, macro, and exact_match.

    Hand derivation across 3 samples (`TAGS` vocabulary):
      Sample 1: expected={electronics, repair}       predicted={electronics, software}
      Sample 2: expected={woodworking}               predicted={woodworking, repair}
      Sample 3: expected={electronics, woodworking}  predicted={woodworking}

    Per-tag counts:
      - electronics: TP=1 (S1), FP=0, FN=1 (S3) -> P=1/1=1.0, R=1/2=0.5, F1=2/3
      - woodworking: TP=2 (S2,S3), FP=0, FN=0   -> P=1.0, R=1.0, F1=1.0
      - repair:      TP=0, FP=1 (S2), FN=1 (S1) -> P=0.0, R=0.0, F1=0.0
      - software:    TP=0, FP=1 (S1), FN=0      -> P=0.0, R=None (0/0), F1=None
      - 3d_printing, laser_cutting, textiles, metalwork: TP=FP=FN=0 -> P=R=F1=None

    Micro totals:
      TP = 1 + 2 + 0 + 0 = 3
      FP = 0 + 0 + 1 + 1 = 2
      FN = 1 + 0 + 1 + 0 = 2
      micro P = 3/5 = 0.6, micro R = 3/5 = 0.6, micro F1 = 6/10 = 0.6

    Macro averages (excluding None / 'n/a'):
      Precision over 4 defined tags (electronics, woodworking, repair, software):
        (1 + 1 + 0 + 0) / 4 = 2/4 = 0.5
      Recall over 3 defined tags (electronics, woodworking, repair):
        (1/2 + 1 + 0) / 3 = 3/6 = 0.5
      F1 over 3 defined tags (electronics, woodworking, repair):
        (2/3 + 1 + 0) / 3 = 5/9
    """
    expected = [
        ["electronics", "repair"],
        ["woodworking"],
        ["electronics", "woodworking"],
    ]
    predicted = [
        ["electronics", "software"],
        ["woodworking", "repair"],
        ["woodworking"],
    ]

    scores = tag_scores(expected, predicted)
    assert scores["sample_count"] == 3

    elec = scores["per_tag"]["electronics"]
    assert (elec["tp"], elec["fp"], elec["fn"], elec["support"]) == (1, 0, 1, 2)
    assert elec["precision"] == pytest.approx(1.0)
    assert elec["recall"] == pytest.approx(0.5)
    assert elec["f1"] == pytest.approx(float(Fraction(2, 3)))

    wood = scores["per_tag"]["woodworking"]
    assert (wood["tp"], wood["fp"], wood["fn"], wood["support"]) == (2, 0, 0, 2)
    assert wood["precision"] == pytest.approx(1.0)
    assert wood["recall"] == pytest.approx(1.0)
    assert wood["f1"] == pytest.approx(1.0)

    repair = scores["per_tag"]["repair"]
    assert (repair["tp"], repair["fp"], repair["fn"], repair["support"]) == (0, 1, 1, 1)
    assert repair["precision"] == pytest.approx(0.0)
    assert repair["recall"] == pytest.approx(0.0)
    assert repair["f1"] == pytest.approx(0.0)

    software = scores["per_tag"]["software"]
    assert (software["tp"], software["fp"], software["fn"], software["support"]) == (0, 1, 0, 0)
    assert software["precision"] == pytest.approx(0.0)
    assert software["recall"] is None
    assert software["f1"] is None

    for unused_tag in ("3d_printing", "laser_cutting", "textiles", "metalwork"):
        unused = scores["per_tag"][unused_tag]
        assert (unused["tp"], unused["fp"], unused["fn"], unused["support"]) == (0, 0, 0, 0)
        assert unused["precision"] is None
        assert unused["recall"] is None
        assert unused["f1"] is None

    micro = scores["micro"]
    assert (micro["tp"], micro["fp"], micro["fn"]) == (3, 2, 2)
    assert micro["precision"] == pytest.approx(0.6)
    assert micro["recall"] == pytest.approx(0.6)
    assert micro["f1"] == pytest.approx(0.6)

    macro = scores["macro"]
    assert macro["defined_counts"] == {"precision": 4, "recall": 3, "f1": 3}
    assert macro["precision"] == pytest.approx(0.5)
    assert macro["recall"] == pytest.approx(0.5)
    assert macro["f1"] == pytest.approx(float(Fraction(5, 9)))

    # Micro != Macro proves pooled counts differ from unweighted ratio mean
    assert micro["precision"] != pytest.approx(macro["precision"])
    assert micro["f1"] != pytest.approx(macro["f1"])

    assert exact_match(expected, predicted) == pytest.approx(0.0)


def test_tag_with_no_predicted_positives_and_no_actual_positives() -> None:
    """Zero-denominator precision vs zero-denominator recall are represented as None ('n/a')."""
    expected = [["woodworking"], ["woodworking"]]
    predicted = [["metalwork"], []]

    scores = tag_scores(expected, predicted)

    # woodworking: 2 actual positives, 0 predicted -> P=None, R=0.0, F1=None
    ww = scores["per_tag"]["woodworking"]
    assert (ww["tp"], ww["fp"], ww["fn"]) == (0, 0, 2)
    assert ww["precision"] is None
    assert ww["recall"] == pytest.approx(0.0)
    assert ww["f1"] is None
    assert format_metric(ww["precision"]) == "n/a"

    # metalwork: 0 actual positives, 1 predicted -> P=0.0, R=None, F1=None
    mw = scores["per_tag"]["metalwork"]
    assert (mw["tp"], mw["fp"], mw["fn"]) == (0, 1, 0)
    assert mw["precision"] == pytest.approx(0.0)
    assert mw["recall"] is None
    assert mw["f1"] is None

    # laser_cutting: 0 actual, 0 predicted -> all None
    lc = scores["per_tag"]["laser_cutting"]
    assert lc["precision"] is None and lc["recall"] is None and lc["f1"] is None

    # Only metalwork has defined P (0.0); only woodworking has defined R (0.0); no F1 defined
    assert scores["macro"] == {
        "precision": pytest.approx(0.0),
        "recall": pytest.approx(0.0),
        "f1": None,
        "defined_counts": {"precision": 1, "recall": 1, "f1": 0},
    }


def test_empty_inputs_and_empty_tag_sets_exact_match_order_and_dedup() -> None:
    """Empty inputs return None safely; empty tag sets match each other in exact_match."""
    empty_scores = tag_scores([], [])
    assert empty_scores["sample_count"] == 0
    assert empty_scores["micro"] == {
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "precision": None,
        "recall": None,
        "f1": None,
    }
    assert empty_scores["macro"] == {
        "precision": None,
        "recall": None,
        "f1": None,
        "defined_counts": {"precision": 0, "recall": 0, "f1": 0},
    }
    assert exact_match([], []) is None

    # Empty tags on both sides (like S27) and reordered/duplicate tags
    expected = [[], ["electronics", "repair"]]
    predicted = [[], ["repair", "electronics", "repair"]]
    assert exact_match(expected, predicted) == pytest.approx(1.0)
    both_empty = tag_scores([[]], [[]])
    assert both_empty["micro"]["precision"] is None
    assert both_empty["micro"]["recall"] is None
    assert both_empty["micro"]["f1"] is None


def test_needs_review_metrics_and_degenerate_all_positive_all_negative_cases() -> None:
    """Verify hand-calculated needs_review metrics (positive class = True) and edge cases."""
    # Hand calculation (5 samples):
    # expected:  [T, T, F, F, F]
    # predicted: [T, F, T, F, F]
    # TP=1, FP=1, TN=2, FN=1
    # accuracy = 3/5 = 0.6, precision = 1/2 = 0.5, recall = 1/2 = 0.5
    scores = review_scores(
        [True, True, False, False, False],
        [True, False, True, False, False],
    )
    assert scores == {
        "sample_count": 5,
        "tp": 1,
        "fp": 1,
        "tn": 2,
        "fn": 1,
        "accuracy": pytest.approx(0.6),
        "precision": pytest.approx(0.5),
        "recall": pytest.approx(0.5),
    }

    # All predicted True (2/5 truly positive): P=2/5=0.4, R=2/2=1.0, Acc=2/5=0.4
    all_pos = review_scores([True, True, False, False, False], [True] * 5)
    assert all_pos["accuracy"] == pytest.approx(0.4)
    assert all_pos["precision"] == pytest.approx(0.4)
    assert all_pos["recall"] == pytest.approx(1.0)

    # All predicted False (2/5 truly positive): Acc=3/5=0.6, P=None (0/0), R=0/2=0.0
    all_neg = review_scores([True, True, False, False, False], [False] * 5)
    assert all_neg["accuracy"] == pytest.approx(0.6)
    assert all_neg["precision"] is None
    assert all_neg["recall"] == pytest.approx(0.0)

    # All predicted False AND all actual False: Acc=1.0, P=None, R=None
    all_tn = review_scores([False, False], [False, False])
    assert all_tn["accuracy"] == pytest.approx(1.0)
    assert all_tn["precision"] is None
    assert all_tn["recall"] is None

    # Empty inputs
    assert review_scores([], []) == {
        "sample_count": 0,
        "tp": 0,
        "fp": 0,
        "tn": 0,
        "fn": 0,
        "accuracy": None,
        "precision": None,
        "recall": None,
    }


def test_consistency_across_runs_tracks_changed_samples_and_tag_order() -> None:
    """consistency counts samples with identical tag sets + needs_review across all runs."""
    run1 = [
        {"sample_id": "S01", "tags": ["repair", "electronics"], "needs_review": False},
        {"sample_id": "S02", "tags": ["3d_printing"], "needs_review": False},
        {"sample_id": "S03", "tags": ["woodworking"], "needs_review": True},
    ]
    run2 = [
        # Same set in reversed order + same needs_review -> STILL consistent
        {"sample_id": "S01", "tags": ["electronics", "repair"], "needs_review": False},
        # Tag added in run2 -> inconsistent
        {"sample_id": "S02", "tags": ["3d_printing", "repair"], "needs_review": False},
        # Flag flipped in run2 -> inconsistent
        {"sample_id": "S03", "tags": ["woodworking"], "needs_review": False},
    ]

    result = consistency([run1, run2])
    assert result == {
        "run_count": 2,
        "sample_count": 3,
        "unchanged_count": 1,
        "consistency": pytest.approx(1 / 3),
        "changed_indices": [1, 2],
        "changed_ids": ["S02", "S03"],
    }

    # Identical tuple runs return 1.0
    tuple_run = [(["woodworking"], False), ([], True)]
    assert consistency([tuple_run, tuple_run])["consistency"] == pytest.approx(1.0)

    # Empty runs still validate length and return consistency=None for 0 samples
    assert consistency([[], []])["consistency"] is None


@pytest.mark.parametrize(
    "fn_call",
    [
        lambda: tag_scores([["repair"]], [["repair"], ["repair"]]),  # length mismatch
        lambda: tag_scores(["repair"], ["repair"]),  # string element instead of tag list
        lambda: tag_scores([["unknown_tag"]], [["repair"]]),  # outside TAGS
        lambda: tag_scores([["repair"]], [[""]]),  # blank tag
        lambda: exact_match([["repair"]], []),  # length mismatch
        lambda: review_scores([True], [True, False]),  # length mismatch
        lambda: review_scores(["false"], [False]),  # str instead of bool
        lambda: review_scores([1], [True]),  # int instead of bool
        lambda: consistency([]),  # zero runs
        lambda: consistency([[([], False)], []]),  # unequal run lengths
        lambda: consistency([[{"tags": ["repair"]}]], labels=TAGS),  # missing needs_review
    ],
)
def test_invalid_inputs_raise_clear_metrics_error(fn_call: object) -> None:
    """Malformed, mismatched, or type-unsafe inputs fail loudly with MetricsError."""
    with pytest.raises(MetricsError):
        fn_call()  # type: ignore[operator]


def test_labelled_sample_smoke_alignment_without_hardcoding() -> None:
    """Real labelled_sample.jsonl records load cleanly into tag_scores and review_scores."""
    records = [
        json.loads(line)
        for line in (DATA_DIR / "labelled_sample.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    exp_tags = [r["expected_tags"] for r in records]
    exp_review = [r["expected_needs_review"] for r in records]

    # Score against empty predictions purely to verify schema & zero-support handling
    scores = tag_scores(exp_tags, [[] for _ in exp_tags])
    assert scores["sample_count"] == len(records)
    assert set(scores["per_tag"].keys()) == set(TAGS)
    assert scores["per_tag"]["laser_cutting"]["support"] == 0
    assert scores["per_tag"]["laser_cutting"]["precision"] is None
    assert scores["per_tag"]["laser_cutting"]["recall"] is None

    rev = review_scores(exp_review, [False for _ in exp_review])
    assert rev["sample_count"] == len(records)
    assert rev["precision"] is None
    assert rev["recall"] == pytest.approx(0.0)
