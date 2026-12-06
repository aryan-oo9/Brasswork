"""Tests for brasswork.config and brasswork.models."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

import brasswork.config as config_mod
from brasswork.config import (
    DEFAULT_DOTENV_PATH,
    ConfigError,
    LLMSettings,
    load_llm_settings,
)
from brasswork.models import (
    ACTIONS,
    CHECKS,
    RESULTS,
    TAGS,
    Application,
    Area,
    Reject,
    RuleResult,
)


def test_import_does_not_require_env_vars() -> None:
    """Importing models and config in a fresh process needs no LLM env vars."""
    clean_env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("LLM_")
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import brasswork.models, brasswork.config",
        ],
        env=clean_env,
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_load_llm_settings_valid() -> None:
    """Valid environment mapping returns normalized LLMSettings."""
    settings = load_llm_settings(
        {
            "LLM_BASE_URL": " https://api.example.com/v1/ ",
            "LLM_MODEL": " gpt-4o-mini ",
            "LLM_API_KEY": " test-secret-key ",
        }
    )
    assert isinstance(settings, LLMSettings)
    assert settings.base_url == "https://api.example.com/v1"
    assert settings.model == "gpt-4o-mini"
    assert settings.api_key == "test-secret-key"
    assert settings.timeout == 60.0


def test_load_llm_settings_optional_timeout() -> None:
    """Optional LLM_TIMEOUT overrides default 60.0; invalid values raise ConfigError."""
    custom = load_llm_settings(
        {
            "LLM_BASE_URL": "https://api.example.com/v1",
            "LLM_MODEL": "gpt-4o-mini",
            "LLM_API_KEY": "test-key",
            "LLM_TIMEOUT": "25.5",
        }
    )
    assert custom.timeout == 25.5

    for bad_timeout in ("abc", "0", "-5"):
        with pytest.raises(ConfigError, match="LLM_TIMEOUT"):
            load_llm_settings(
                {
                    "LLM_BASE_URL": "https://api.example.com/v1",
                    "LLM_MODEL": "gpt-4o-mini",
                    "LLM_API_KEY": "test-key",
                    "LLM_TIMEOUT": bad_timeout,
                }
            )


def test_load_llm_settings_reads_os_environ_when_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When env is omitted, settings are read from os.environ at call time."""
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LLM_MODEL", "qwen2.5:3b-instruct")
    monkeypatch.setenv("LLM_API_KEY", "ollama")

    settings = load_llm_settings()
    assert settings.base_url == "http://localhost:11434/v1"
    assert settings.model == "qwen2.5:3b-instruct"
    assert settings.api_key == "ollama"


@pytest.mark.parametrize("missing_var", ["LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"])
def test_load_llm_settings_missing_variable(missing_var: str) -> None:
    """Missing variable raises ConfigError naming the variable and --offline."""
    env = {
        "LLM_BASE_URL": "https://api.example.com/v1",
        "LLM_MODEL": "gpt-4o-mini",
        "LLM_API_KEY": "test-key",
    }
    del env[missing_var]

    with pytest.raises(ConfigError) as exc_info:
        load_llm_settings(env)

    message = str(exc_info.value)
    assert missing_var in message
    assert "--offline" in message


@pytest.mark.parametrize("blank_value", ["", "   ", "\t\n"])
@pytest.mark.parametrize("blank_var", ["LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"])
def test_load_llm_settings_blank_variable(blank_var: str, blank_value: str) -> None:
    """Blank variable raises ConfigError naming it and suggesting --offline."""
    env = {
        "LLM_BASE_URL": "https://api.example.com/v1",
        "LLM_MODEL": "gpt-4o-mini",
        "LLM_API_KEY": "test-key",
    }
    env[blank_var] = blank_value

    with pytest.raises(ConfigError) as exc_info:
        load_llm_settings(env)

    message = str(exc_info.value)
    assert blank_var in message
    assert "--offline" in message
    if blank_var == "LLM_API_KEY":
        assert "placeholder" in message.lower()


@pytest.mark.parametrize(
    "bad_url",
    ["not-a-url", "ftp://example.com/v1", "http://", "/v1", "api.example.com"],
)
def test_load_llm_settings_invalid_base_url(bad_url: str) -> None:
    """Non-HTTP(S) or hostless URL raises ConfigError naming LLM_BASE_URL."""
    with pytest.raises(ConfigError) as exc_info:
        load_llm_settings(
            {
                "LLM_BASE_URL": bad_url,
                "LLM_MODEL": "gpt-4o-mini",
                "LLM_API_KEY": "test-key",
            }
        )

    assert "LLM_BASE_URL" in str(exc_info.value)


def test_api_key_not_exposed_in_repr_or_errors() -> None:
    """Secret API key never appears in settings repr/str or ConfigError messages."""
    secret = "sk-super-secret-value-12345"
    settings = load_llm_settings(
        {
            "LLM_BASE_URL": "https://api.example.com/v1",
            "LLM_MODEL": "gpt-4o-mini",
            "LLM_API_KEY": secret,
        }
    )
    assert secret not in repr(settings)
    assert secret not in str(settings)

    with pytest.raises(ConfigError) as exc_info:
        load_llm_settings(
            {
                "LLM_BASE_URL": "invalid-url",
                "LLM_MODEL": "gpt-4o-mini",
                "LLM_API_KEY": secret,
            }
        )
    assert secret not in str(exc_info.value)


def test_load_llm_settings_loads_project_dotenv_without_mutating_environ(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When os.environ lacks LLM_*, load_llm_settings loads DEFAULT_DOTENV_PATH."""
    assert DEFAULT_DOTENV_PATH == Path(__file__).resolve().parents[1] / ".env"

    for var in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_TIMEOUT"):
        monkeypatch.delenv(var, raising=False)

    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "# Comment line\n"
        'LLM_BASE_URL="https://dotenv.example.com/v1/"\n'
        "LLM_MODEL=dotenv-model\n"
        "LLM_API_KEY=dotenv-secret-key\n"
        "LLM_TIMEOUT=15\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config_mod, "DEFAULT_DOTENV_PATH", dotenv_file)

    settings = load_llm_settings()
    assert settings.base_url == "https://dotenv.example.com/v1"
    assert settings.model == "dotenv-model"
    assert settings.api_key == "dotenv-secret-key"
    assert settings.timeout == 15.0
    assert "LLM_API_KEY" not in os.environ


def test_os_environ_overrides_dotenv_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit OS environment variables take precedence over .env values."""
    for var in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_TIMEOUT"):
        monkeypatch.delenv(var, raising=False)

    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "LLM_BASE_URL=https://dotenv.example.com/v1\n"
        "LLM_MODEL=dotenv-model\n"
        "LLM_API_KEY=dotenv-secret\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_MODEL", "os-override-model")

    settings = load_llm_settings(dotenv_path=dotenv_file)
    assert settings.base_url == "https://dotenv.example.com/v1"
    assert settings.model == "os-override-model"
    assert settings.api_key == "dotenv-secret"


def test_missing_dotenv_or_partial_dotenv_raises_clear_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing .env or missing required variable in .env raises clear ConfigError."""
    for var in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_TIMEOUT"):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setattr(config_mod, "DEFAULT_DOTENV_PATH", tmp_path / "missing.env")
    with pytest.raises(ConfigError, match="LLM_BASE_URL"):
        load_llm_settings()

    partial = tmp_path / "partial.env"
    partial.write_text(
        "LLM_BASE_URL=https://dotenv.example.com/v1\n"
        "LLM_MODEL=dotenv-model\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        load_llm_settings(dotenv_path=partial)


def test_model_constants() -> None:
    """Canonical constants match the data dictionary and architecture."""
    assert len(TAGS) == 8
    assert TAGS == (
        "woodworking",
        "electronics",
        "3d_printing",
        "laser_cutting",
        "textiles",
        "metalwork",
        "software",
        "repair",
    )
    assert CHECKS == ("area_open", "age", "induction", "availability")
    assert RESULTS == ("pass", "fail", "unclear")
    assert ACTIONS == ("book_induction", "ask_for_information", "decline")


def test_model_dataclasses_and_default_isolation() -> None:
    """Shared dataclasses instantiate cleanly without sharing mutable defaults."""
    reject = Reject(line_number=156, application_id="", reason="invalid JSON")
    assert reject.line_number == 156

    area = Area(
        area_id="WOOD",
        name="Woodshop",
        min_age=16,
        guardian_below=18,
        induction="IND-WOOD",
        open_slots=[("Tue", "18:00", "21:00")],
    )
    assert area.status == "open"

    result = RuleResult("APP-1", "ELEC", "age", "pass", "age 20")
    assert result.result == "pass"

    app1 = Application(application_id="APP-1")
    app2 = Application(application_id="APP-2")
    app1.issues.append("missing dob")
    app1.requested_areas.append("ELEC")

    assert app2.issues == []
    assert app2.requested_areas == []
