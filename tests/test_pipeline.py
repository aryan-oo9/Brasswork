"""Integration and CLI tests for U5.3 offline pipeline (`brasswork.pipeline` & CLI)."""

import csv
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest

from brasswork.__main__ import main
from brasswork.config import ConfigError, LLMSettings
from brasswork.draft_schema import DRAFT_FIELDS
from brasswork.pipeline import PipelineError, run, run_with_stats

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


def _write_fixture_inputs(input_dir: Path) -> None:
    """Create a small self-contained fixture dataset in input_dir."""
    input_dir.mkdir(parents=True, exist_ok=True)
    areas_payload = {
        "as_of": "2026-12-01",
        "slot_timezone": "Asia/Kolkata",
        "areas": [
            {
                "area_id": "CRAFT",
                "name": "Craft Room",
                "min_age": 16,
                "guardian_below": 18,
                "induction": "IND-CRAFT",
                "open_slots": [["Mon", "17:00", "20:00"]],
                "capacity": 6,
                "status": "open",
            },
            {
                "area_id": "KILN",
                "name": "Kiln Room",
                "min_age": 18,
                "guardian_below": 18,
                "induction": "IND-KILN",
                "open_slots": [["Sat", "10:00", "14:00"]],
                "capacity": 4,
                "status": "closed",
                "closed_until": "2027-02-01",
            },
        ],
    }
    (input_dir / "areas.json").write_text(
        json.dumps(areas_payload), encoding="utf-8"
    )

    lines = [
        # Line 1: older submission by Asha (superseded by line 3)
        json.dumps(
            {
                "application_id": "APP-1",
                "submitted_at": "2026-11-01T10:00:00+05:30",
                "channel": "web",
                "applicant": {
                    "name": "Asha Rao",
                    "email": "asha@example.org",
                    "phone": "+917000111111",
                    "date_of_birth": "1995-05-01",
                },
                "guardian": None,
                "requested_areas": ["CRAFT"],
                "availability": {
                    "timezone": "Asia/Kolkata",
                    "windows": [{"day": "Mon", "from": "17:00", "to": "19:00"}],
                    "notes": "",
                },
                "experience": "I enjoy woodworking.",
                "project_idea": "A wooden tray.",
                "inductions": [],
            }
        ),
        # Line 2: malformed JSON line
        '{"application_id": "BROKEN"',
        # Line 3: newer submission by Asha (current)
        json.dumps(
            {
                "application_id": "APP-2",
                "submitted_at": "2026-11-10T10:00:00+05:30",
                "channel": "web",
                "applicant": {
                    "name": "Asha Rao",
                    "email": "ASHA@EXAMPLE.ORG",
                    "phone": "+917000111111",
                    "date_of_birth": "1995-05-01",
                },
                "guardian": None,
                "requested_areas": ["CRAFT", "KILN"],
                "availability": {
                    "timezone": "Asia/Kolkata",
                    "windows": [{"day": "Mon", "from": "17:00", "to": "19:00"}],
                    "notes": "",
                },
                "experience": "I have asthma and enjoy woodworking.",
                "project_idea": "Build a wooden shelf.",
                "inductions": [
                    {"induction": "IND-CRAFT", "completed_on": "2026-06-01"}
                ],
            }
        ),
    ]
    (input_dir / "applications.jsonl").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def test_offline_pipeline_creates_all_four_files_with_network_blocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline run works with sockets blocked and zero LLM env vars, creating output dir."""
    for var in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    def _fail_if_config_loaded(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("Offline mode must never load LLM config or .env")

    monkeypatch.setattr("brasswork.pipeline.load_llm_settings", _fail_if_config_loaded)
    monkeypatch.setattr("brasswork.drafter.load_llm_settings", _fail_if_config_loaded)

    def _block_network(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Offline mode must not make network calls")

    monkeypatch.setattr(socket.socket, "connect", _block_network)

    in_dir = tmp_path / "inputs"
    out_dir = tmp_path / "missing_nested" / "out"
    _write_fixture_inputs(in_dir)

    summary = run(in_dir, out_dir, offline=True)

    assert summary == {
        "valid_applications": 2,
        "rejected": 1,
        "superseded": 1,
        "current": 1,
        "rule_checks": 5,  # 4 for CRAFT + 1 area_open fail for KILN
        "drafts": 1,
        "needs_review": 1,  # asthma triggers health review signal
    }

    for filename in (
        "rejected.csv",
        "superseded.csv",
        "rule_checks.csv",
        "drafts.jsonl",
    ):
        assert (out_dir / filename).is_file()

    with (out_dir / "rejected.csv").open("r", encoding="utf-8", newline="") as f:
        rej_rows = list(csv.reader(f))
    assert rej_rows == [
        ["line_number", "application_id", "reason"],
        ["2", "", rej_rows[1][2]],
    ]

    with (out_dir / "superseded.csv").open("r", encoding="utf-8", newline="") as f:
        sup_rows = list(csv.reader(f))
    assert sup_rows == [
        ["application_id", "replaced_by"],
        ["APP-1", "APP-2"],
    ]

    with (out_dir / "rule_checks.csv").open("r", encoding="utf-8", newline="") as f:
        rule_rows = list(csv.reader(f))
    assert rule_rows[0] == ["application_id", "area_id", "check", "result", "detail"]
    assert len(rule_rows) == 6

    draft_lines = (out_dir / "drafts.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(draft_lines) == 1
    draft = json.loads(draft_lines[0])
    assert tuple(draft.keys()) == DRAFT_FIELDS
    assert draft["application_id"] == "APP-2"
    assert draft["drafted_by"] == "offline"
    assert draft["model"] == ""
    assert draft["needs_review"] is True
    assert "woodworking" in draft["tags"]


def test_offline_pipeline_is_byte_identical_across_reruns(tmp_path: Path) -> None:
    """Two runs on identical input produce byte-identical output files."""
    in_dir = tmp_path / "inputs"
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    _write_fixture_inputs(in_dir)

    run(in_dir, out_a, offline=True)
    run(in_dir, out_b, offline=True)

    for filename in (
        "rejected.csv",
        "superseded.csv",
        "rule_checks.csv",
        "drafts.jsonl",
    ):
        assert (out_a / filename).read_bytes() == (out_b / filename).read_bytes()


def test_pipeline_refuses_same_input_and_output_directory(tmp_path: Path) -> None:
    """Pipeline refuses --output equal to --input so input data is never overwritten."""
    in_dir = tmp_path / "data"
    _write_fixture_inputs(in_dir)
    before_bytes = (in_dir / "applications.jsonl").read_bytes()

    with pytest.raises(PipelineError, match="must not be the same"):
        run(in_dir, in_dir, offline=True)

    assert (in_dir / "applications.jsonl").read_bytes() == before_bytes
    assert not (in_dir / "rejected.csv").exists()


def test_pipeline_without_offline_missing_config_fails_cleanly_without_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Running without --offline and without LLM_* env or .env fails early with actionable error."""
    for var in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_TIMEOUT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("brasswork.config.DEFAULT_DOTENV_PATH", tmp_path / "missing.env")

    in_dir = tmp_path / "inputs"
    out_dir = tmp_path / "out"
    _write_fixture_inputs(in_dir)

    with pytest.raises(ConfigError, match="LLM_BASE_URL"):
        run(in_dir, out_dir, offline=False)

    exit_code = main(["--input", str(in_dir), "--output", str(out_dir)])
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert exit_code != 0
    assert "LLM_BASE_URL" in combined
    assert "--offline" in combined
    assert "Traceback" not in combined
    assert not out_dir.exists()


def test_llm_pipeline_with_fake_chat_cache_and_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """LLM pipeline uses settings, caches replies in cache_dir, supports --limit, and prints counts."""
    in_dir = tmp_path / "inputs"
    out_dir = tmp_path / "out"
    cache_dir = tmp_path / "var" / "llm_cache"
    _write_fixture_inputs(in_dir)

    settings = LLMSettings(
        base_url="https://api.example.com/v1",
        model="fake-model",
        api_key="very-secret-token",
    )
    calls = 0

    def fake_chat(messages: object, active_settings: LLMSettings) -> str:
        nonlocal calls
        calls += 1
        assert active_settings.api_key == "very-secret-token"
        return json.dumps(
            {
                "tags": ["woodworking"],
                "summary": "Applicant plans to build a wooden shelf.",
                "suggested_areas": [{"area_id": "CRAFT", "reason": "Woodworking craft"}],
                "evidence": [
                    {"field": "project_idea", "quote": "Build a wooden shelf."}
                ],
                "questions_for_staff": ["Confirm craft induction."],
                "needs_review": False,
                "review_reasons": [],
            }
        )

    summary_1, stats_1 = run_with_stats(
        in_dir,
        out_dir,
        offline=False,
        limit=1,
        cache_dir=cache_dir,
        settings=settings,
        chat_fn=fake_chat,
    )
    assert calls == 1
    assert summary_1["drafts"] == 1
    assert stats_1.llm_fresh == 1
    assert stats_1.cache_hits == 0
    assert stats_1.offline_fallbacks == 0

    # Rerun hits disk cache without calling chat_fn again.
    summary_2, stats_2 = run_with_stats(
        in_dir,
        out_dir,
        offline=False,
        limit=1,
        cache_dir=cache_dir,
        settings=settings,
        chat_fn=fake_chat,
    )
    assert calls == 1
    assert summary_2 == summary_1
    assert stats_2.llm_fresh == 0
    assert stats_2.cache_hits == 1
    assert stats_2.offline_fallbacks == 0

    # CLI wiring without --offline using mocked chat_fn and env vars
    monkeypatch.setenv("LLM_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    monkeypatch.setenv("LLM_API_KEY", "very-secret-token")
    monkeypatch.setattr("brasswork.drafter.chat", fake_chat)
    monkeypatch.setattr("brasswork.drafter.DEFAULT_CACHE_DIR", cache_dir)
    monkeypatch.setattr(
        "brasswork.pipeline.LLMCache",
        lambda d=None: __import__("brasswork.drafter", fromlist=["LLMCache"]).LLMCache(
            cache_dir if d is None else d
        ),
    )

    exit_code = main(
        ["--input", str(in_dir), "--output", str(tmp_path / "cli_out"), "--limit", "1"]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "very-secret-token" not in (captured.out + captured.err)
    assert "llm_drafts=1" in captured.out
    assert "cache_hits=1" in captured.out
    assert "offline_fallbacks=0" in captured.out


def test_cli_llm_mode_loads_dotenv_file_and_keeps_secret_hidden(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI without --offline resolves credentials from project .env when OS env is unset."""
    for var in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_TIMEOUT"):
        monkeypatch.delenv(var, raising=False)

    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "LLM_BASE_URL=https://dotenv.example.com/v1\n"
        "LLM_MODEL=dotenv-fake-model\n"
        "LLM_API_KEY=dotenv-secret-token-xyz\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("brasswork.config.DEFAULT_DOTENV_PATH", dotenv_file)

    in_dir = tmp_path / "inputs"
    out_dir = tmp_path / "cli_dotenv_out"
    cache_dir = tmp_path / "var" / "llm_cache"
    _write_fixture_inputs(in_dir)

    seen_models: list[str] = []

    def fake_chat(_messages: object, active_settings: LLMSettings) -> str:
        seen_models.append(active_settings.model)
        assert active_settings.base_url == "https://dotenv.example.com/v1"
        assert active_settings.api_key == "dotenv-secret-token-xyz"
        return json.dumps(
            {
                "tags": ["woodworking"],
                "summary": "Applicant plans to build a wooden shelf.",
                "suggested_areas": [{"area_id": "CRAFT", "reason": "Woodworking craft"}],
                "evidence": [{"field": "project_idea", "quote": "Build a wooden shelf."}],
                "questions_for_staff": [],
                "needs_review": False,
                "review_reasons": [],
            }
        )

    monkeypatch.setattr("brasswork.drafter.chat", fake_chat)
    monkeypatch.setattr(
        "brasswork.pipeline.LLMCache",
        lambda d=None: __import__("brasswork.drafter", fromlist=["LLMCache"]).LLMCache(
            cache_dir if d is None else d
        ),
    )

    exit_code = main(
        ["--input", str(in_dir), "--output", str(out_dir), "--limit", "1"]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert seen_models == ["dotenv-fake-model"]
    assert "dotenv-secret-token-xyz" not in (captured.out + captured.err)
    assert "llm_drafts=1" in captured.out


def test_cli_missing_input_errors_cleanly(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing input directory or missing input files produce non-zero exit."""
    missing = tmp_path / "missing_dir"
    out_dir = tmp_path / "out"
    exit_code = main(["--input", str(missing), "--output", str(out_dir), "--offline"])
    captured = capsys.readouterr()
    assert exit_code != 0
    assert "does not exist" in (captured.out + captured.err).lower()

    empty_in = tmp_path / "empty_in"
    empty_in.mkdir()
    exit_code_2 = main(["--input", str(empty_in), "--output", str(out_dir), "--offline"])
    captured_2 = capsys.readouterr()
    assert exit_code_2 != 0
    assert "not found" in (captured_2.out + captured_2.err).lower()


def test_cli_subprocess_cwd_independent_and_full_real_dataset(tmp_path: Path) -> None:
    """`python -m brasswork` runs from an unrelated working directory on real data."""
    out_dir = tmp_path / "real_out"
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("LLM_")
    }
    env["PYTHONPATH"] = str(REPO_ROOT)

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "brasswork",
            "--input",
            str(DATA_DIR),
            "--output",
            str(out_dir),
            "--offline",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "drafts=205" in proc.stdout

    draft_lines = (out_dir / "drafts.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(draft_lines) == 205
    parsed_drafts = [json.loads(line) for line in draft_lines]
    assert all(tuple(d.keys()) == DRAFT_FIELDS for d in parsed_drafts)
    assert all(d["drafted_by"] == "offline" and d["model"] == "" for d in parsed_drafts)
    assert sum(1 for d in parsed_drafts if d["needs_review"]) == 19

    with (out_dir / "rejected.csv").open("r", encoding="utf-8", newline="") as f:
        assert len(list(csv.reader(f))) == 5  # header + 4 rejects
    with (out_dir / "superseded.csv").open("r", encoding="utf-8", newline="") as f:
        assert list(csv.reader(f)) == [
            ["application_id", "replaced_by"],
            ["APP-76366", "APP-24485"],
        ]
    with (out_dir / "rule_checks.csv").open("r", encoding="utf-8", newline="") as f:
        assert len(list(csv.reader(f))) == 963  # header + 962 rule rows
