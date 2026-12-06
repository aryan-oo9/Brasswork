# Brasswork Evaluation Report (Offline Baseline)

## 1. Run Metadata

| Field | Value |
|---|---|
| Status | `COMPLETE` |
| Generated at | `2026-12-06T11:25:22+05:30` |
| Mode | `offline` |
| Model | `n/a (offline keyword drafter)` |
| Prompt version | `n/a` |
| Labelled samples | 30 |
| Planned runs | 1 |
| Cache policy | not used (offline mode) |
| Checkpoint file | `none` |
| Resumed run | `False` |
| Latency methodology | `time.perf_counter()` per individual uncached draft; fresh model/offline calls only (fallbacks/cache hits excluded) |

## 2. Draft Source & Fallback Accounting

| Metric | Count |
|---|---|
| Planned draft attempts (`runs * samples`) | 30 |
| Completed attempts | 30 |
| Unfinished attempts | 0 |
| Evaluated drafts (included in metrics) | 30 |
| Excluded fallback drafts | 0 |
| Fresh LLM drafts (`llm_fresh`) | 0 |
| Preserved via checkpoint resume | 0 |
| Offline mode drafts (`offline`) | 30 |
| Production cache hits (`cache_hit`) | 0 |
| Invalid-response fallbacks | 0 |
| Endpoint-failure fallbacks | 0 |
| Circuit-breaker fallbacks (stopped early) | 0 |

## 3. Aggregate Tag Metrics

*Evaluated across 30 actual non-fallback draft observations (exact set matching). Macro averages exclude undefined (`n/a`) tags.*

| Metric | Precision | Recall | F1 | Notes |
|---|---|---|---|---|
| Micro | 0.952 | 0.952 | 0.952 | TP=40, FP=2, FN=2 |
| Macro | 0.964 | 0.956 | 0.957 | Defined tags: P=7/8, R=7/8, F1=7/8 |
| Exact tag match | — | — | 0.867 | Identical tag sets (`set(expected) == set(predicted)`) |

## 4. Per-Tag Breakdown

| Tag | Support | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| `woodworking` | 5 | 4 | 0 | 1 | 1.000 | 0.800 | 0.889 |
| `electronics` | 6 | 6 | 1 | 0 | 0.857 | 1.000 | 0.923 |
| `3d_printing` | 6 | 6 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| `laser_cutting` | 0 | 0 | 0 | 0 | n/a | n/a | n/a |
| `textiles` | 5 | 5 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| `metalwork` | 6 | 6 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| `software` | 5 | 5 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| `repair` | 9 | 8 | 1 | 1 | 0.889 | 0.889 | 0.889 |

## 5. `needs_review` Classification (`positive class = True`)

| Metric | Value |
|---|---|
| Evaluated observations | 30 |
| Confusion counts | TP=4, FP=0, TN=26, FN=0 |
| Accuracy | 1.000 |
| Precision | 1.000 |
| Recall | 1.000 |

## 6. Latency Summary (Fresh Uncached Calls Only)

| Stat | Value |
|---|---|
| Timed drafts | 30 |
| Mean (s) | 0.000 |
| Median (s) | 0.000 |
| Max (s) | 0.000 |

## 7. Qualitative Error Analysis (Run 1 Evaluated Samples)

### Wrong / Missed Tag Cases

| Sample ID | Expected Tags | Predicted Tags | Missed | Incorrect Extra |
|---|---|---|---|---|
| S06 | software | electronics, software | — | electronics |
| S11 | electronics, woodworking | electronics | woodworking | — |
| S12 | electronics, metalwork | electronics, metalwork, repair | — | repair |
| S30 | electronics, repair | electronics | repair | — |

### Unsupported Predicted Tags (Dropped by Schema Validator)

None observed across evaluated runs.

### `needs_review` False Positives and False Negatives (Run 1)

None — 0 false positives and 0 false negatives on Run 1.

## Limits and Methodology Notes

- `labelled_sample.jsonl` contains 30 items with zero actual positives for `laser_cutting`, so `laser_cutting` recall/F1 are `n/a` and excluded from macro averages.
- Offline keyword rules overlap heavily with wording in this 30-item sample and can generalize worse on unseen phrasing; LLM metrics exclude any offline fallback drafts.
