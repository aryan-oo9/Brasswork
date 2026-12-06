"""Runtime configuration loading for Brasswork."""

from collections.abc import Mapping
from dataclasses import dataclass, field
import os
from pathlib import Path
from urllib.parse import urlparse

from dotenv import dotenv_values

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_DOTENV_PATH: Path = PROJECT_ROOT / ".env"

REQUIRED_LLM_VARS: tuple[str, ...] = (
    "LLM_BASE_URL",
    "LLM_MODEL",
    "LLM_API_KEY",
)
DEFAULT_LLM_TIMEOUT: float = 60.0


class ConfigError(ValueError):
    """Raised when required LLM configuration is missing or invalid."""


@dataclass(frozen=True)
class LLMSettings:
    """Settings for calling an OpenAI-compatible chat completions endpoint."""

    base_url: str
    model: str
    api_key: str = field(repr=False)
    timeout: float = DEFAULT_LLM_TIMEOUT


def _read_dotenv_mapping(dotenv_path: Path) -> dict[str, str]:
    """Read key-value pairs from a .env file without mutating os.environ."""
    if not dotenv_path.is_file():
        return {}
    try:
        raw_values = dotenv_values(dotenv_path=dotenv_path, encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(
            f"Could not read configuration file {dotenv_path.name}."
        ) from exc
    return {
        key: value
        for key, value in raw_values.items()
        if isinstance(value, str)
    }


def _read_required_var(env: Mapping[str, str], name: str) -> str:
    """Read a required non-empty setting from an environment mapping."""
    if name not in env or env[name] is None:
        raise ConfigError(
            f"Missing required environment variable {name}. "
            "Set it or run with --offline."
        )
    raw = env[name]
    if not isinstance(raw, str):
        raise ConfigError(
            f"Environment variable {name} must be a string. "
            "Set a valid value or run with --offline."
        )
    cleaned = raw.strip()
    if not cleaned:
        if name == "LLM_API_KEY":
            raise ConfigError(
                "Environment variable LLM_API_KEY is empty. "
                "Set an API key (or any placeholder for local runtimes) "
                "or run with --offline."
            )
        raise ConfigError(
            f"Environment variable {name} is empty. "
            "Set a non-empty value or run with --offline."
        )
    return cleaned


def _validate_base_url(url: str) -> str:
    """Validate and normalize the LLM API base URL."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigError(
            "Environment variable LLM_BASE_URL must be a valid http or https URL "
            "(for example, https://api.example.com/v1)."
        )
    return url.rstrip("/")


def _read_timeout(env: Mapping[str, str]) -> float:
    """Read optional positive LLM_TIMEOUT seconds, defaulting to 60.0."""
    raw = env.get("LLM_TIMEOUT")
    if raw is None or not isinstance(raw, str) or not raw.strip():
        return DEFAULT_LLM_TIMEOUT
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ConfigError(
            "Environment variable LLM_TIMEOUT must be a positive number."
        ) from exc
    if value <= 0:
        raise ConfigError(
            "Environment variable LLM_TIMEOUT must be greater than zero."
        )
    return value


def load_llm_settings(
    env: Mapping[str, str] | None = None,
    *,
    dotenv_path: str | Path | None = None,
) -> LLMSettings:
    """Load and validate LLM endpoint settings from env, falling back to project .env."""
    if env is not None:
        source: Mapping[str, str] = env
    else:
        target_dotenv = (
            DEFAULT_DOTENV_PATH if dotenv_path is None else Path(dotenv_path)
        )
        file_values = _read_dotenv_mapping(target_dotenv)
        # Explicit OS environment variables always take precedence over .env entries.
        source = {**file_values, **os.environ}

    base_url = _validate_base_url(_read_required_var(source, "LLM_BASE_URL"))
    model = _read_required_var(source, "LLM_MODEL")
    api_key = _read_required_var(source, "LLM_API_KEY")
    timeout = _read_timeout(source)

    return LLMSettings(base_url=base_url, model=model, api_key=api_key, timeout=timeout)