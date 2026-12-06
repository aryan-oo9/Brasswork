"""Tests for U6.2 evaluation runner and report generator (`brasswork.evaluate`)."""

import hashlib
import json
from pathlib import Path
import socket

import pytest

from brasswork.config import LLMSettings
from brasswork.evaluate import (
    DEFAULT_CHECKPOINT_DIR,
    EvalError,
    build_checkpoint_path,
    evaluate_runs,
    load_labelled_sample,
    main,
    run_evaluation,
    summarise_latencies,
)
from brasswork.llm_client import LLMError, QuotaExhaustedError
from brasswork.prompts import PROMPT_VERSION
from brasswork.ingest import load_areas

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


def _write_eval_fixture(input_dir: Path, records: list[dict[str, object]]) -> None:
    """Create a small areas.json + labelled_sample.jsonl fixture."""
    input_dir.mkdir(parents=True, exist_ok=True)
    areas_payload = {
        "as_of": "2026-12-01",
        "slot_timezone": "Asia/Kolkata",
        "areas": [
            {
                "area_id": "WOOD",
                "name": "Woodshop",
                "min_age": 18,
                "guardian_below": 18,
                "induction": "IND-WOOD",
                "open_slots": [["Tue", "18:00", "21:00"]],
                "status": "open",
            },
            {
                "area_id": "ELEC",
                "name": "Electronics",
                "min_age": 14,
                "guardian_below": 18,
                "induction": "IND-ELEC",
                "open_slots": [["Sat", "10:00", "13:00"]],
                "status": "open",
            },
        ],
    }
    (input_dir / "areas.json").write_text(json.dumps(areas_payload), encoding="utf-8")
    (input_dir / "labelled_sample.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + ("\n" if records else ""),
        encoding="utf-8",
    )


def _sample_records() -> list[dict[str, object]]:
    return [
        {
            "sample_id": "S01",
            "experience": "I have built wooden shelves with hand tools.",
            "project_idea": "Build a wooden side table.",
            "expected_tags": ["woodworking"],
            "expected_needs_review": False,
        },
        {
            "sample_id": "S02",
            "experience": "I solder Arduino circuits at home.",
            "project_idea": "Build a sensor hub.",
            "expected_tags": ["electronics"],
            "expected_needs_review": False,
        },
        {
            "sample_id": "S03",
            "experience": "I have asthma and prefer quiet repair.",
            "project_idea": "Repair broken kitchen radios.",
            "expected_tags": ["electronics", "repair"],
            "expected_needs_review": True,
        },
    ]


def test_load_labelled_sample_valid_real_and_fixture(tmp_path: Path) -> None:
    """Valid labelled_sample.jsonl loads cleanly for both fixtures and real data."""
    real_samples = load_labelled_sample(DATA_DIR / "labelled_sample.jsonl")
    assert len(real_samples) == 30
    assert real_samples[0].sample_id == "S01"
    assert real_samples[-1].sample_id == "S30"

    in_dir = tmp_path / "inputs"
    _write_eval_fixture(in_dir, _sample_records())
    loaded = load_labelled_sample(in_dir / "labelled_sample.jsonl")
    assert [s.sample_id for s in loaded] == ["S01", "S02", "S03"]


@pytest.mark.parametrize(
    ("bad_content", "match"),
    [
        ("", "empty"),
        ('{"sample_id": "S01"}\n', "expected_tags"),
        ('{"sample_id": "", "expected_tags": [], "expected_needs_review": false}\n', "sample_id"),
        ('{"sample_id": "S01", "expected_tags": ["not_a_tag"], "expected_needs_review": false}\n', "invalid expected tag"),
        ('{"sample_id": "S01", "expected_tags": [], "expected_needs_review": "false"}\n', "strict bool"),
        (
            '{"sample_id": "S01", "expected_tags": [], "expected_needs_review": false}\n'
            '{"sample_id": "S01", "expected_tags": [], "expected_needs_review": false}\n',
            "Duplicate sample_id",
        ),
        ("{broken json\n", "Malformed JSON"),
    ],
)
def test_load_labelled_sample_rejects_malformed_or_missing_files(
    tmp_path: Path,
    bad_content: str,
    match: str,
) -> None:
    """Missing or malformed labelled_sample.jsonl inputs fail loudly with EvalError."""
    with pytest.raises(EvalError, match="not found"):
        load_labelled_sample(tmp_path / "does_not_exist.jsonl")

    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text(bad_content, encoding="utf-8")
    with pytest.raises(EvalError, match=match):
        load_labelled_sample(bad_file)


def test_summarise_latencies_handles_empty_and_non_empty() -> None:
    """Empty latency list returns count=0 and None stats; non-empty returns exact numbers."""
    assert summarise_latencies([]) == {
        "count": 0,
        "mean": None,
        "median": None,
        "min": None,
        "max": None,
    }
    summary = summarise_latencies([0.2, 0.4, 0.9])
    assert summary["count"] == 3
    assert summary["mean"] == pytest.approx(0.5)
    assert summary["median"] == pytest.approx(0.4)
    assert summary["min"] == pytest.approx(0.2)
    assert summary["max"] == pytest.approx(0.9)


def test_offline_evaluation_blocks_network_and_writes_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline evaluation runs with no LLM vars, blocked sockets, and valid Markdown output."""
    for var in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_TIMEOUT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("brasswork.config.DEFAULT_DOTENV_PATH", tmp_path / "missing.env")
    monkeypatch.setattr(
        "brasswork.evaluate.load_llm_settings",
        lambda: (_ for _ in ()).throw(AssertionError("Offline eval must not load LLM settings")),
    )
    monkeypatch.setattr(
        socket.socket,
        "connect",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Offline eval must not connect")),
    )

    in_dir = tmp_path / "inputs"
    out_dir = tmp_path / "out"
    _write_eval_fixture(in_dir, _sample_records())

    exit_code = main(
        [
            "--input",
            str(in_dir),
            "--output",
            str(out_dir),
            "--offline",
            "--eval-name",
            "eval_offline.md",
        ]
    )
    assert exit_code == 0

    report_path = out_dir / "eval_offline.md"
    assert report_path.is_file()
    text = report_path.read_text(encoding="utf-8")
    assert "# Brasswork Evaluation Report (Offline Baseline)" in text
    assert "| Mode | `offline` |" in text
    assert "| Labelled samples | 3 |" in text
    assert "| Excluded fallback drafts | 0 |" in text
    assert "Wrong / Missed Tag Cases" in text


def test_llm_evaluation_bypasses_cache_tracks_consistency_unsupported_and_fallbacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LLM eval bypasses production cache, excludes fallbacks from metrics, and tracks variation."""
    in_dir = tmp_path / "inputs"
    out_dir = tmp_path / "out"
    _write_eval_fixture(in_dir, _sample_records())

    # Pre-seed an isolated temp cache dir to prove evaluate does not read or modify it.
    fake_prod_cache = tmp_path / "var" / "llm_cache"
    fake_prod_cache.mkdir(parents=True)
    canary_file = fake_prod_cache / "canary.json"
    canary_bytes = b'{"response_text": "CANARY_MUST_NOT_CHANGE"}'
    canary_file.write_bytes(canary_bytes)
    monkeypatch.setattr("brasswork.drafter.DEFAULT_CACHE_DIR", fake_prod_cache)

    settings = LLMSettings(
        base_url="https://api.example.com/v1",
        model="fake-eval-model",
        api_key="eval-secret-key",
    )

    ticks = iter([float(i) for i in range(1, 50)])
    call_counter = 0

    def fake_chat(messages: list[dict[str, str]], _settings: LLMSettings) -> str:
        nonlocal call_counter
        call_counter += 1
        user_payload = json.loads(messages[-1]["content"]) if "experience" in messages[-1]["content"] else json.loads(messages[1]["content"])
        exp = user_payload["experience"]

        # S01: always accurate woodworking (with an unsupported tag in run 1 call #1)
        if "wooden shelves" in exp:
            tags = ["woodworking", "carpentry_custom"] if call_counter == 1 else ["woodworking"]
            return json.dumps(
                {
                    "tags": tags,
                    "summary": "Built shelves with hand tools and plans a wooden table.",
                    "suggested_areas": [{"area_id": "WOOD", "reason": "Woodshop project"}],
                    "evidence": [{"field": "experience", "quote": "I have built wooden shelves with hand tools."}],
                    "questions_for_staff": [],
                    "needs_review": False,
                    "review_reasons": [],
                }
            )

        # S02: flips between ["electronics"] and ["electronics", "repair"] across runs -> consistency drift!
        if "Arduino circuits" in exp:
            tags = ["electronics"] if call_counter in (2, 5) else ["electronics", "repair"]
            return json.dumps(
                {
                    "tags": tags,
                    "summary": "Solders Arduino circuits and plans a sensor hub.",
                    "suggested_areas": [{"area_id": "ELEC", "reason": "Electronics match"}],
                    "evidence": [{"field": "experience", "quote": "I solder Arduino circuits at home."}],
                    "questions_for_staff": [],
                    "needs_review": False,
                    "review_reasons": [],
                }
            )

        # S03: invalid reply twice on run 1 (calls 3 & 4 -> invalid_response_fallback), then succeeds on runs 2 & 3!
        if call_counter <= 4:
            return "not valid json"
        return json.dumps(
            {
                "tags": ["electronics", "repair"],
                "summary": "Mentions asthma and prefers repairing radios.",
                "suggested_areas": [{"area_id": "ELEC", "reason": "Repair work"}],
                "evidence": [{"field": "experience", "quote": "I have asthma and prefer quiet repair."}],
                "questions_for_staff": [],
                "needs_review": True,
                "review_reasons": ["mentions asthma"],
            }
        )

    out_path, report = run_evaluation(
        in_dir,
        out_dir,
        offline=False,
        runs=3,
        settings=settings,
        chat_fn=fake_chat,
        clock_fn=lambda: next(ticks),
    )

    assert out_path == out_dir.resolve() / "eval.md"
    assert out_path.is_file()

    # Cache untouched and unused
    assert canary_file.read_bytes() == canary_bytes
    assert list(fake_prod_cache.iterdir()) == [canary_file]
    assert report["aggregate_counts"]["cache_hit"] == 0

    # Accounting: 9 attempts total -> 8 fresh LLM drafts + 1 invalid-response fallback (excluded!)
    assert report["aggregate_counts"]["total_attempts"] == 9
    assert report["aggregate_counts"]["llm_fresh"] == 8
    assert report["aggregate_counts"]["invalid_response_fallback"] == 1
    assert report["evaluated_drafts"] == 8
    assert report["excluded_drafts"] == 1
    assert report["excluded_details"][0]["sample_id"] == "S03"
    assert report["excluded_details"][0]["source"] == "invalid_response_fallback"

    # Timed drafts count strictly fresh LLM drafts only (8, not 9)
    assert report["latency"]["count"] == 8

    # Consistency skips S03 (which fell back in Run 1) and flags S01 (needs_review flipped via dropped tag) & S02 (tag changed in run 3)
    assert report["consistency"]["excluded_ids"] == ["S03"]
    assert report["consistency"]["changed_ids"] == ["S01", "S02"]

    markdown = out_path.read_text(encoding="utf-8")
    assert "fake-eval-model" in markdown
    assert "eval-secret-key" not in markdown
    assert "carpentry_custom" in markdown  # unsupported tag captured
    assert "### Excluded Fallback Samples" in markdown
    assert "Comparison: LLM vs. Offline Baseline" in markdown


def test_all_endpoint_failures_mark_metrics_na_and_exclude_fallbacks(
    tmp_path: Path,
) -> None:
    """When endpoint errors force fallback for every item, model quality metrics become None ('n/a')."""
    in_dir = tmp_path / "inputs"
    _write_eval_fixture(
        in_dir,
        [
            *_sample_records(),
            {
                "sample_id": "S04",
                "experience": "Woodworking project.",
                "project_idea": "Chair.",
                "expected_tags": ["woodworking"],
                "expected_needs_review": False,
            },
        ],
    )
    areas, _, _ = load_areas(in_dir / "areas.json")
    samples = load_labelled_sample(in_dir / "labelled_sample.jsonl")

    calls = 0

    def always_503(_m: object, _s: LLMSettings) -> str:
        nonlocal calls
        calls += 1
        raise LLMError("LLM request failed with HTTP 503")

    report = evaluate_runs(
        samples,
        areas,
        offline=False,
        runs=1,
        settings=LLMSettings("https://api.example.com/v1", "m", "k"),
        chat_fn=always_503,
        max_consecutive_failures=3,
    )

    assert calls == 3  # stopped after 3 consecutive endpoint failures; 4th used circuit breaker
    assert report["evaluated_drafts"] == 0
    assert report["excluded_drafts"] == 4
    assert report["aggregate_counts"]["endpoint_failure_fallback"] == 3
    assert report["aggregate_counts"]["circuit_breaker_fallback"] == 1
    assert report["overall_scores"]["tag_scores"]["micro"]["f1"] is None
    assert report["overall_scores"]["exact_match"] is None
    assert report["overall_scores"]["review_scores"]["accuracy"] is None
    assert report["latency"]["count"] == 0


def test_evaluation_rejects_bad_cli_args_and_preserves_data_hashes(
    tmp_path: Path,
) -> None:
    """Rejects unsafe --eval-name / invalid --runs; real dataset hashes stay identical."""
    before = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(DATA_DIR.glob("*"))
    }

    assert main(["--input", str(tmp_path / "missing"), "--offline"]) != 0
    assert main(["--input", str(DATA_DIR), "--output", str(tmp_path), "--offline", "--runs", "0"]) != 0
    assert main(["--input", str(DATA_DIR), "--output", str(tmp_path), "--offline", "--eval-name", "../escape.md"]) != 0

    after = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(DATA_DIR.glob("*"))
    }
    assert after == before


def test_checkpoint_incremental_save_on_quota_stop_and_resume_completes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Quota exhaustion halts cleanly, saves completed fresh drafts, and --resume finishes remaining items."""
    in_dir = tmp_path / "inputs"
    out_dir = tmp_path / "out"
    ckpt_path = tmp_path / "var" / "eval_checkpoints" / "eval__m__v1.1.json"
    _write_eval_fixture(in_dir, _sample_records())

    settings = LLMSettings("https://api.groq.com/openai/v1", "mock-model", "gsk_secret")
    monkeypatch.setenv("LLM_BASE_URL", settings.base_url)
    monkeypatch.setenv("LLM_MODEL", settings.model)
    monkeypatch.setenv("LLM_API_KEY", settings.api_key)

    first_phase_calls = 0

    def quota_mid_run2(messages: list[dict[str, str]], _s: LLMSettings) -> str:
        nonlocal first_phase_calls
        first_phase_calls += 1
        # Succeed on Run 1 (S01, S02, S03) and Run 2 (S01), fail on Run 2 (S02)
        if first_phase_calls == 5:
            raise QuotaExhaustedError(
                "LLM quota exhausted (HTTP 429); stopping without retrying: "
                "[code=rate_limit_exceeded] Limit 200000 tokens per day (TPD)."
            )
        user_json = json.loads(messages[1]["content"])
        exp = user_json["experience"]
        if "wooden shelves" in exp:
            tags = ["woodworking"]
        elif "Arduino" in exp:
            tags = ["electronics"]
        else:
            tags = ["electronics", "repair"]
        return json.dumps(
            {
                "tags": tags,
                "summary": "Neutral summary.",
                "suggested_areas": [],
                "evidence": [],
                "questions_for_staff": [],
                "needs_review": "asthma" in exp,
                "review_reasons": ["mentions asthma"] if "asthma" in exp else [],
            }
        )

    monkeypatch.setattr("brasswork.drafter.chat", quota_mid_run2)
    exit_code_1 = main(
        [
            "--input",
            str(in_dir),
            "--output",
            str(out_dir),
            "--runs",
            "3",
            "--checkpoint",
            str(ckpt_path),
        ]
    )
    captured_1 = capsys.readouterr()

    assert exit_code_1 == 1
    assert first_phase_calls == 5  # stopped immediately at 2:S02 without retrying remaining items
    assert ckpt_path.is_file()
    ckpt_data = json.loads(ckpt_path.read_text(encoding="utf-8"))
    assert ckpt_data["status"] == "incomplete"
    assert sorted(ckpt_data["entries"].keys()) == ["1:S01", "1:S02", "1:S03", "2:S01"]
    assert all(
        e["model"] == "mock-model" and e["prompt_version"] == PROMPT_VERSION and e["source"] == "llm_fresh"
        for e in ckpt_data["entries"].values()
    )
    assert "--resume" in captured_1.err

    partial_md = (out_dir / "eval.md").read_text(encoding="utf-8")
    assert "INCOMPLETE EVALUATION (4/9 attempts completed)" in partial_md
    assert "| Status | `INCOMPLETE` |" in partial_md
    assert "| 1 | `COMPLETE` (3/3)" in partial_md
    assert "| 2 | `INCOMPLETE` (1/3)" in partial_md
    assert "| 3 | `INCOMPLETE` (0/3)" in partial_md
    assert "Need at least 2 completed runs for cross-run consistency" in partial_md
    assert "gsk_secret" not in partial_md

    # Now resume after quota recovery -> only the 5 remaining combinations call the model!
    resumed_calls = 0

    def healthy_resume_chat(messages: list[dict[str, str]], _s: LLMSettings) -> str:
        nonlocal resumed_calls
        resumed_calls += 1
        user_json = json.loads(messages[1]["content"])
        exp = user_json["experience"]
        if "wooden shelves" in exp:
            tags = ["woodworking"]
        elif "Arduino" in exp:
            tags = ["electronics"]
        else:
            tags = ["electronics", "repair"]
        return json.dumps(
            {
                "tags": tags,
                "summary": "Neutral summary.",
                "suggested_areas": [],
                "evidence": [],
                "questions_for_staff": [],
                "needs_review": "asthma" in exp,
                "review_reasons": ["mentions asthma"] if "asthma" in exp else [],
            }
        )

    monkeypatch.setattr("brasswork.drafter.chat", healthy_resume_chat)
    exit_code_2 = main(
        [
            "--input",
            str(in_dir),
            "--output",
            str(out_dir),
            "--runs",
            "3",
            "--checkpoint",
            str(ckpt_path),
            "--resume",
        ]
    )
    captured_2 = capsys.readouterr()

    assert exit_code_2 == 0
    assert resumed_calls == 5  # skipped 1:S01..1:S03 and 2:S01; executed only 2:S02, 2:S03, 3:S01..3:S03
    assert "completed=9/9" in captured_2.out

    final_ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    assert final_ckpt["status"] == "complete"
    assert len(final_ckpt["entries"]) == 9

    final_md = (out_dir / "eval.md").read_text(encoding="utf-8")
    assert "| Status | `COMPLETE` |" in final_md
    assert "| Preserved via checkpoint resume | 4 |" in final_md
    assert "| Fresh LLM drafts (`llm_fresh`) | 9 |" in final_md
    assert "| Production cache hits (`cache_hit`) | 0 |" in final_md
    assert "| Excluded fallback drafts | 0 |" in final_md
    assert "Samples consistent across complete runs:** 3/3" in final_md


def test_resume_validates_checkpoint_presence_and_model_compatibility(
    tmp_path: Path,
) -> None:
    """--resume errors cleanly if checkpoint is missing or recorded under another model/runs."""
    in_dir = tmp_path / "inputs"
    out_dir = tmp_path / "out"
    _write_eval_fixture(in_dir, _sample_records())
    missing_ckpt = tmp_path / "missing.json"

    settings_a = LLMSettings("https://api.example.com/v1", "model-a", "k")
    settings_b = LLMSettings("https://api.example.com/v1", "model-b", "k")

    with pytest.raises(EvalError, match="Checkpoint file not found"):
        run_evaluation(
            in_dir,
            out_dir,
            runs=2,
            settings=settings_a,
            checkpoint_path=missing_ckpt,
            resume=True,
        )

    # Create a checkpoint with model-a stopping cleanly at attempt 1
    ckpt_file = build_checkpoint_path("eval.md", "model-a", PROMPT_VERSION, checkpoint_dir=tmp_path)
    run_evaluation(
        in_dir,
        out_dir,
        runs=2,
        settings=settings_a,
        checkpoint_path=ckpt_file,
        chat_fn=lambda _m, _s: (_ for _ in ()).throw(QuotaExhaustedError("TPD quota reached")),
    )
    assert DEFAULT_CHECKPOINT_DIR.parent.name == "var"

    with pytest.raises(EvalError, match="model-a"):
        run_evaluation(
            in_dir,
            out_dir,
            runs=2,
            settings=settings_b,
            checkpoint_path=ckpt_file,
            resume=True,
        )

    with pytest.raises(EvalError, match="--runs"):
        run_evaluation(
            in_dir,
            out_dir,
            runs=3,
            settings=settings_a,
            checkpoint_path=ckpt_file,
            resume=True,
        )
