"""Draft orchestration, JSON extraction, retry, fallback, and caching for Brasswork."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
import hashlib
import inspect
import json
import logging
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from typing import Any

from brasswork.config import LLMSettings, load_llm_settings
from brasswork.draft_schema import DraftValidationError, finalise_draft
from brasswork.llm_client import LLMError, QuotaExhaustedError, chat
from brasswork.models import Application, Area
from brasswork.offline import draft_offline
from brasswork.prompts import PROMPT_VERSION, build_messages, build_payload

LOGGER = logging.getLogger(__name__)

MAX_CONSECUTIVE_ENDPOINT_FAILURES: int = 3
DEFAULT_CACHE_DIR: Path = (
    Path(__file__).resolve().parents[1] / "var" / "llm_cache"
)

_FENCE_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_AUTH_OR_NOT_FOUND_RE = re.compile(r"\bHTTP\s+(?:401|403|404)\b|\((?:HTTP\s+)?(?:401|403|404)\)")

ChatFn = Callable[..., str]


class DrafterError(ValueError):
    """Raised when drafting arguments or configuration are invalid."""


class DraftParseError(DrafterError):
    """Raised when a model response does not contain a valid JSON object."""


@dataclass
class DraftStats:
    """Non-overlapping completion and fallback counters for a pipeline run."""

    total: int = 0
    llm_fresh: int = 0
    cache_hits: int = 0
    invalid_response_fallbacks: int = 0
    endpoint_failure_fallbacks: int = 0
    circuit_breaker_fallbacks: int = 0
    endpoint_failures: int = 0
    stopped_early: bool = False

    @property
    def llm_drafts(self) -> int:
        """Total drafts whose final source is the LLM (fresh calls + cache hits)."""
        return self.llm_fresh + self.cache_hits

    @property
    def offline_fallbacks(self) -> int:
        """Total applications in LLM mode completed via offline fallback."""
        return (
            self.invalid_response_fallbacks
            + self.endpoint_failure_fallbacks
            + self.circuit_breaker_fallbacks
        )


def _decode_first_dict_in_text(text: str) -> dict[str, Any] | None:
    """Scan left-to-right for the first JSON object (`dict`) in arbitrary text."""
    decoder = json.JSONDecoder()
    idx = 0
    while True:
        start = text.find("{", idx)
        if start == -1:
            return None
        try:
            parsed, _end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            idx = start + 1
            continue
        if isinstance(parsed, dict):
            return parsed
        idx = start + 1


def extract_first_json_object(text: str) -> dict[str, Any]:
    """Extract the first valid JSON object from plain JSON, prose, or code fences."""
    if not isinstance(text, str) or not text.strip():
        raise DraftParseError("Model reply is empty.")

    stripped = text.strip()
    try:
        whole = json.loads(stripped)
    except json.JSONDecodeError:
        whole = None
    else:
        if isinstance(whole, dict):
            return whole
        raise DraftParseError(
            f"Model reply JSON must be an object, got {type(whole).__name__}."
        )

    for match in _FENCE_BLOCK_RE.finditer(text):
        fenced_body = match.group(1).strip()
        if not fenced_body:
            continue
        try:
            fenced_whole = json.loads(fenced_body)
        except json.JSONDecodeError:
            fenced_obj = _decode_first_dict_in_text(fenced_body)
            if fenced_obj is not None:
                return fenced_obj
        else:
            if isinstance(fenced_whole, dict):
                return fenced_whole

    found = _decode_first_dict_in_text(text)
    if found is not None:
        return found

    raise DraftParseError("Model reply did not contain a valid JSON object.")


def build_cache_key(
    settings: LLMSettings,
    messages: Sequence[Mapping[str, str]],
    *,
    prompt_version: str = PROMPT_VERSION,
) -> str:
    """Compute a stable SHA-256 key from base_url, model, prompt_version, and messages."""
    material = {
        "base_url": settings.base_url.rstrip("/"),
        "model": settings.model,
        "prompt_version": prompt_version,
        "messages": [dict(msg) for msg in messages],
    }
    encoded = json.dumps(
        material,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class LLMCache:
    """Atomic disk cache for validated raw LLM response strings under var/."""

    def __init__(self, cache_dir: str | Path = DEFAULT_CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> str | None:
        """Return cached response text for key, or None on miss/unreadable file."""
        path = self._entry_path(key)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict):
            return None
        response_text = payload.get("response_text")
        if not isinstance(response_text, str) or not response_text.strip():
            return None
        return response_text

    def set(
        self,
        key: str,
        response_text: str,
        *,
        model: str,
        prompt_version: str = PROMPT_VERSION,
    ) -> Path:
        """Write a validated raw LLM reply atomically without storing secrets or PII."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        target = self._entry_path(key)
        record = {
            "cache_key": key,
            "model": model,
            "prompt_version": prompt_version,
            "response_text": response_text,
        }
        serialized = json.dumps(record, ensure_ascii=False, indent=2) + "\n"

        tmp_path: Path | None = None
        try:
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.cache_dir,
                prefix=f".{key}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
                handle.write(serialized)
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return target


def _invoke_chat(
    chat_fn: ChatFn,
    messages: Sequence[Mapping[str, str]],
    settings: LLMSettings,
) -> str:
    """Call chat_fn cleanly whether or not a custom test double accepts response_format."""
    try:
        sig = inspect.signature(chat_fn)
        accepts_response_format = "response_format" in sig.parameters or any(
            param.kind is inspect.Parameter.VAR_KEYWORD
            for param in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_response_format = False

    if accepts_response_format:
        return chat_fn(
            messages,
            settings,
            response_format={"type": "json_object"},
        )
    return chat_fn(messages, settings)


def _finalise_offline_draft(
    app: Application,
    areas: Mapping[str, Area],
    *,
    as_of: str | date | None = None,
    possible_duplicates: Mapping[str, list[str]] | None = None,
    fallback_reason: str | None = None,
) -> dict[str, Any]:
    """Build and validate a deterministic offline draft, optionally marked as a fallback."""
    raw = draft_offline(app, areas)
    if fallback_reason:
        raw["needs_review"] = True
        raw["review_reasons"] = [*raw.get("review_reasons", []), fallback_reason]
    return finalise_draft(
        raw,
        app,
        areas,
        {"drafted_by": "offline", "model": ""},
        as_of=as_of,
        possible_duplicates=possible_duplicates,
    )


def _finalise_llm_reply(
    reply_text: str,
    app: Application,
    areas: Mapping[str, Area],
    model_name: str,
    *,
    as_of: str | date | None = None,
    possible_duplicates: Mapping[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Extract first JSON object from model text and validate through finalise_draft."""
    parsed = extract_first_json_object(reply_text)
    return finalise_draft(
        parsed,
        app,
        areas,
        {"drafted_by": "llm", "model": model_name},
        as_of=as_of,
        possible_duplicates=possible_duplicates,
    )


def _is_fatal_config_http_error(exc: LLMError) -> bool:
    """Return True when LLMError reports a fatal 401/403/404 configuration error."""
    return bool(_AUTH_OR_NOT_FOUND_RE.search(str(exc)))


def _draft_one_uncached(
    app: Application,
    areas: Mapping[str, Area],
    *,
    base_messages: list[dict[str, str]],
    cache_key: str,
    settings: LLMSettings,
    cache: LLMCache | None,
    use_cache: bool,
    chat_fn: ChatFn,
    as_of: str | date | None,
    possible_duplicates: Mapping[str, list[str]] | None,
) -> tuple[dict[str, Any], str]:
    """Call endpoint up to twice (initial + one repair retry), or return invalid fallback.

    Returns `(final_draft, outcome)` where `outcome` is `"llm_fresh"` or
    `"invalid_fallback"`.
    """
    attempt_messages: list[list[dict[str, str]]] = [
        base_messages,
        [
            *base_messages,
            {
                "role": "user",
                "content": (
                    "Your previous reply was invalid or did not match the required JSON "
                    "schema. Reply with ONLY one valid JSON object matching the schema."
                ),
            },
        ],
    ]

    for attempt_index, messages in enumerate(attempt_messages):
        reply_text = _invoke_chat(chat_fn, messages, settings)
        try:
            draft = _finalise_llm_reply(
                reply_text,
                app,
                areas,
                settings.model,
                as_of=as_of,
                possible_duplicates=possible_duplicates,
            )
        except (DraftParseError, DraftValidationError) as exc:
            LOGGER.warning(
                "Invalid model reply for %s (attempt %d/2): %s",
                app.application_id,
                attempt_index + 1,
                type(exc).__name__,
            )
            continue

        if use_cache and cache is not None:
            cache.set(
                cache_key,
                reply_text,
                model=settings.model,
                prompt_version=PROMPT_VERSION,
            )
        return draft, "llm_fresh"

    fallback = _finalise_offline_draft(
        app,
        areas,
        as_of=as_of,
        possible_duplicates=possible_duplicates,
        fallback_reason="model reply invalid",
    )
    return fallback, "invalid_fallback"


def _try_cached_draft(
    app: Application,
    areas: Mapping[str, Area],
    *,
    cache: LLMCache | None,
    use_cache: bool,
    cache_key: str,
    model_name: str,
    as_of: str | date | None,
    possible_duplicates: Mapping[str, list[str]] | None,
) -> dict[str, Any] | None:
    """Return a finalised LLM draft from disk cache, or None on miss/unusable entry."""
    if not use_cache or cache is None:
        return None
    cached_reply = cache.get(cache_key)
    if cached_reply is None:
        return None
    try:
        return _finalise_llm_reply(
            cached_reply,
            app,
            areas,
            model_name,
            as_of=as_of,
            possible_duplicates=possible_duplicates,
        )
    except (DraftParseError, DraftValidationError):
        LOGGER.warning(
            "Ignoring unreadable cached reply for %s; calling endpoint.",
            app.application_id,
        )
        return None


def make_draft(
    app: Application,
    areas: Mapping[str, Area],
    *,
    offline: bool = True,
    settings: LLMSettings | None = None,
    cache: LLMCache | None = None,
    use_cache: bool = True,
    chat_fn: ChatFn | None = None,
    as_of: str | date | None = None,
    possible_duplicates: Mapping[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Generate and validate a reviewer draft for one current application."""
    if offline:
        return _finalise_offline_draft(
            app,
            areas,
            as_of=as_of,
            possible_duplicates=possible_duplicates,
        )

    active_settings = load_llm_settings() if settings is None else settings
    active_cache = (
        None if not use_cache else (LLMCache() if cache is None else cache)
    )
    active_chat = chat if chat_fn is None else chat_fn

    payload = build_payload(app, areas)
    base_messages = build_messages(payload)
    cache_key = build_cache_key(
        active_settings, base_messages, prompt_version=PROMPT_VERSION
    )

    cached_draft = _try_cached_draft(
        app,
        areas,
        cache=active_cache,
        use_cache=use_cache,
        cache_key=cache_key,
        model_name=active_settings.model,
        as_of=as_of,
        possible_duplicates=possible_duplicates,
    )
    if cached_draft is not None:
        return cached_draft

    try:
        draft, _outcome = _draft_one_uncached(
            app,
            areas,
            base_messages=base_messages,
            cache_key=cache_key,
            settings=active_settings,
            cache=active_cache,
            use_cache=use_cache,
            chat_fn=active_chat,
            as_of=as_of,
            possible_duplicates=possible_duplicates,
        )
        return draft
    except QuotaExhaustedError:
        raise
    except LLMError as exc:
        if _is_fatal_config_http_error(exc):
            raise
        LOGGER.warning(
            "LLM endpoint failed for %s; falling back to offline: %s",
            app.application_id,
            exc,
        )
        return _finalise_offline_draft(
            app,
            areas,
            as_of=as_of,
            possible_duplicates=possible_duplicates,
            fallback_reason="model endpoint unavailable",
        )


def draft_applications(
    applications: Sequence[Application],
    areas: Mapping[str, Area],
    *,
    offline: bool = True,
    settings: LLMSettings | None = None,
    cache: LLMCache | None = None,
    use_cache: bool = True,
    chat_fn: ChatFn | None = None,
    as_of: str | date | None = None,
    possible_duplicates: Mapping[str, list[str]] | None = None,
    max_consecutive_failures: int = MAX_CONSECUTIVE_ENDPOINT_FAILURES,
    progress: bool = False,
) -> tuple[list[dict[str, Any]], DraftStats]:
    """Draft a sequence of current applications with cache, fallback, and circuit breaker."""
    if max_consecutive_failures < 1:
        raise DrafterError("max_consecutive_failures must be at least 1.")

    stats = DraftStats(total=len(applications))
    drafts: list[dict[str, Any]] = []

    if offline:
        for app in applications:
            drafts.append(
                _finalise_offline_draft(
                    app,
                    areas,
                    as_of=as_of,
                    possible_duplicates=possible_duplicates,
                )
            )
        return drafts, stats

    active_settings = load_llm_settings() if settings is None else settings
    active_cache = (
        None if not use_cache else (LLMCache() if cache is None else cache)
    )
    active_chat = chat if chat_fn is None else chat_fn

    consecutive_failures = 0
    had_live_success = False
    circuit_open = False

    for index, app in enumerate(applications, start=1):
        payload = build_payload(app, areas)
        base_messages = build_messages(payload)
        cache_key = build_cache_key(
            active_settings, base_messages, prompt_version=PROMPT_VERSION
        )

        # Serve cache hits even if live endpoint calls were stopped earlier (0 network calls).
        cached_draft = _try_cached_draft(
            app,
            areas,
            cache=active_cache,
            use_cache=use_cache,
            cache_key=cache_key,
            model_name=active_settings.model,
            as_of=as_of,
            possible_duplicates=possible_duplicates,
        )
        if cached_draft is not None:
            drafts.append(cached_draft)
            stats.cache_hits += 1
            if progress:
                print(
                    f"[{index}/{stats.total}] {app.application_id}: cache_hit",
                    file=sys.stderr,
                )
            continue

        if circuit_open:
            drafts.append(
                _finalise_offline_draft(
                    app,
                    areas,
                    as_of=as_of,
                    possible_duplicates=possible_duplicates,
                    fallback_reason="model endpoint calls stopped after consecutive failures",
                )
            )
            stats.circuit_breaker_fallbacks += 1
            if progress:
                print(
                    f"[{index}/{stats.total}] {app.application_id}: offline_fallback(stopped_early)",
                    file=sys.stderr,
                )
            continue

        try:
            draft, outcome = _draft_one_uncached(
                app,
                areas,
                base_messages=base_messages,
                cache_key=cache_key,
                settings=active_settings,
                cache=active_cache,
                use_cache=use_cache,
                chat_fn=active_chat,
                as_of=as_of,
                possible_duplicates=possible_duplicates,
            )
        except QuotaExhaustedError:
            raise
        except LLMError as exc:
            if not had_live_success and stats.endpoint_failures == 0 and _is_fatal_config_http_error(exc):
                raise

            stats.endpoint_failures += 1
            stats.endpoint_failure_fallbacks += 1
            consecutive_failures += 1
            drafts.append(
                _finalise_offline_draft(
                    app,
                    areas,
                    as_of=as_of,
                    possible_duplicates=possible_duplicates,
                    fallback_reason="model endpoint unavailable",
                )
            )
            LOGGER.warning(
                "LLM endpoint error for %s (%d consecutive): %s",
                app.application_id,
                consecutive_failures,
                exc,
            )
            if progress:
                print(
                    f"[{index}/{stats.total}] {app.application_id}: offline_fallback(endpoint_error)",
                    file=sys.stderr,
                )

            if consecutive_failures >= max_consecutive_failures:
                circuit_open = True
                stats.stopped_early = True
                remaining_uncached = stats.total - index
                warning = (
                    f"WARNING: Stopping LLM endpoint calls after {consecutive_failures} "
                    f"consecutive failures; up to {remaining_uncached} remaining "
                    "application(s) will be completed offline."
                )
                LOGGER.warning(warning)
                print(warning, file=sys.stderr)
            continue

        drafts.append(draft)
        if outcome == "llm_fresh":
            stats.llm_fresh += 1
            consecutive_failures = 0
            had_live_success = True
            outcome_label = "llm_fresh"
        else:
            stats.invalid_response_fallbacks += 1
            outcome_label = "offline_fallback(invalid_reply)"

        if progress:
            print(
                f"[{index}/{stats.total}] {app.application_id}: {outcome_label}",
                file=sys.stderr,
            )

    if stats.stopped_early:
        affected = stats.endpoint_failure_fallbacks + stats.circuit_breaker_fallbacks
        LOGGER.warning(
            "LLM endpoint calls were stopped early; %d application(s) drafted offline due to endpoint outages.",
            affected,
        )

    return drafts, stats
