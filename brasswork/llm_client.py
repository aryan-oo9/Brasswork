"""Standard-library HTTP client for OpenAI-compatible chat completions."""

from collections.abc import Callable, Mapping, Sequence
import json
import logging
import re
import time
from typing import Any
import urllib.error
import urllib.request

from brasswork.config import LLMSettings, load_llm_settings

LOGGER = logging.getLogger(__name__)

MAX_RETRIES: int = 3
BASE_RETRY_DELAY: float = 1.0
MAX_RETRY_DELAY: float = 60.0
DEFAULT_USER_AGENT: str = "Brasswork/0.1.0"
_MAX_ERROR_BODY_BYTES: int = 8192
_MAX_ERROR_DETAIL_CHARS: int = 400

_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-+/=]+")
_AUTH_HEADER_RE = re.compile(r"(?i)\bAuthorization\s*:\s*[^\s,;\"']+")
_API_KEY_TOKEN_RE = re.compile(r"\b(?:gsk|sk)-[A-Za-z0-9._\-]{6,}\b")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_QUOTA_EXHAUSTED_RE = re.compile(
    r"(?i)\b(?:insufficient_quota|quota_exceeded|billing_hard_limit_reached|"
    r"tokens\s+per\s+day|requests\s+per\s+day|daily\s+(?:limit|quota)|tpd|rpd)\b"
    r"|exceeded\s+your\s+current\s+quota"
)

TransportFn = Callable[
    [urllib.request.Request, float],
    tuple[int, Mapping[str, str], bytes],
]


class LLMError(RuntimeError):
    """Raised when an LLM request fails or returns an unusable response."""


class QuotaExhaustedError(LLMError):
    """Raised when the provider reports exhausted daily/account quota (do not retry)."""


def _scrub_secret(text: str, secret: str) -> str:
    """Ensure API keys, Bearer tokens, and auth headers never appear in errors/logs."""
    cleaned = text
    if secret:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _BEARER_RE.sub("Bearer [REDACTED]", cleaned)
    cleaned = _AUTH_HEADER_RE.sub("Authorization: [REDACTED]", cleaned)
    cleaned = _API_KEY_TOKEN_RE.sub("[REDACTED]", cleaned)
    return cleaned


def _sanitize_error_detail(text: str, secret: str) -> str:
    """Scrub secrets, collapse whitespace, and cap length for safe error messages."""
    scrubbed = _scrub_secret(text, secret)
    compact = " ".join(scrubbed.split())
    if len(compact) > _MAX_ERROR_DETAIL_CHARS:
        return compact[: _MAX_ERROR_DETAIL_CHARS - 3].rstrip() + "..."
    return compact


def _read_http_error_body(exc: urllib.error.HTTPError) -> str:
    """Safely read and decode a bounded HTTP error response body if available."""
    if getattr(exc, "fp", None) is None:
        return ""
    try:
        raw = exc.read(_MAX_ERROR_BODY_BYTES)
    except Exception:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace").strip()
    if isinstance(raw, str):
        return raw.strip()
    return ""


def _extract_http_error_detail(exc: urllib.error.HTTPError, secret: str) -> str:
    """Extract sanitized structured error code and message from an HTTPError body."""
    body_text = _read_http_error_body(exc)
    if not body_text:
        return ""

    try:
        parsed = json.loads(body_text)
    except json.JSONDecodeError:
        stripped_html = _HTML_TAG_RE.sub(" ", body_text)
        return _sanitize_error_detail(stripped_html, secret)

    if not isinstance(parsed, dict):
        return _sanitize_error_detail(str(parsed), secret)

    error_obj = parsed.get("error")
    nested = error_obj if isinstance(error_obj, dict) else parsed

    message = ""
    for candidate in (
        nested.get("message"),
        parsed.get("error_description"),
        parsed.get("detail"),
        parsed.get("message"),
        error_obj if isinstance(error_obj, str) else None,
    ):
        if isinstance(candidate, str) and candidate.strip():
            message = candidate.strip()
            break

    code = ""
    for candidate in (
        nested.get("code"),
        parsed.get("code"),
        nested.get("type"),
    ):
        if isinstance(candidate, (str, int)) and str(candidate).strip():
            code = str(candidate).strip()
            break

    if code and message:
        combined = f"[code={code}] {message}"
    elif message:
        combined = message
    elif code:
        combined = f"[code={code}]"
    else:
        return ""

    return _sanitize_error_detail(combined, secret)


def _default_transport(
    request: urllib.request.Request,
    timeout: float,
) -> tuple[int, Mapping[str, str], bytes]:
    """Execute an HTTP request using standard-library urllib."""
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, response.headers, response.read()


def _parse_retry_after(headers: Mapping[str, str]) -> float | None:
    """Parse a numeric Retry-After header in seconds if present."""
    for key, value in headers.items():
        if key.casefold() == "retry-after":
            try:
                delay = float(str(value).strip())
            except ValueError:
                return None
            return max(0.0, delay)
    return None


def _is_quota_exhausted(
    detail: str, headers: Mapping[str, str] | None
) -> bool:
    """Return True when HTTP 429 indicates exhausted daily/account quota, not short burst."""
    if detail and _QUOTA_EXHAUSTED_RE.search(detail):
        return True
    if headers is not None:
        retry_after = _parse_retry_after(headers)
        if retry_after is not None and retry_after >= 300.0:
            return True
    return False


def _compute_retry_delay(attempt: int, headers: Mapping[str, str] | None) -> float:
    """Compute bounded exponential backoff respecting numeric Retry-After."""
    backoff = BASE_RETRY_DELAY * (2**attempt)
    if headers is not None:
        retry_after = _parse_retry_after(headers)
        if retry_after is not None:
            backoff = max(backoff, retry_after)
    return min(backoff, MAX_RETRY_DELAY)


def _extract_content(raw_body: bytes) -> str:
    """Decode JSON body and extract non-empty choices[0].message.content."""
    try:
        decoded = raw_body.decode("utf-8")
        data = json.loads(decoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LLMError("Model endpoint returned non-JSON response") from exc

    if not isinstance(data, dict):
        raise LLMError("Model endpoint response JSON must be an object")

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMError("Model endpoint response is missing 'choices'")

    first = choices[0]
    if not isinstance(first, dict):
        raise LLMError("Model endpoint choice entry must be an object")

    message = first.get("message")
    if not isinstance(message, dict):
        raise LLMError("Model endpoint choice is missing 'message'")

    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise LLMError("Model endpoint returned empty content")

    return content


def _build_request(
    endpoint: str,
    settings: LLMSettings,
    messages: Sequence[Mapping[str, str]],
    response_format: Mapping[str, Any] | None,
) -> urllib.request.Request:
    """Construct the JSON POST request for OpenAI-compatible chat completions."""
    body: dict[str, Any] = {
        "model": settings.model,
        "messages": [dict(msg) for msg in messages],
        "temperature": 0,
    }
    if response_format is not None:
        body["response_format"] = dict(response_format)

    encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
    return urllib.request.Request(
        url=endpoint,
        data=encoded,
        headers={
            "Authorization": f"Bearer {settings.api_key}",
            "Content-Type": "application/json",
            "User-Agent": DEFAULT_USER_AGENT,
        },
        method="POST",
    )


def chat(
    messages: Sequence[Mapping[str, str]],
    settings: LLMSettings | None = None,
    *,
    response_format: Mapping[str, Any] | None = None,
    max_retries: int = MAX_RETRIES,
    sleep_fn: Callable[[float], None] = time.sleep,
    transport: TransportFn | None = None,
) -> str:
    """Send chat completion messages and return choices[0].message.content."""
    active_settings = load_llm_settings() if settings is None else settings
    endpoint = f"{active_settings.base_url.rstrip('/')}/chat/completions"
    send_request = _default_transport if transport is None else transport
    active_response_format = response_format
    retried_without_response_format = False

    attempt = 0
    while True:
        request = _build_request(
            endpoint, active_settings, messages, active_response_format
        )
        try:
            _status, _headers, body = send_request(request, active_settings.timeout)
            return _extract_content(body)

        except urllib.error.HTTPError as exc:
            code = exc.code
            if (
                code == 400
                and active_response_format is not None
                and not retried_without_response_format
            ):
                LOGGER.warning(
                    "HTTP 400 with response_format; retrying once without response_format"
                )
                active_response_format = None
                retried_without_response_format = True
                continue

            if code == 401:
                detail = _extract_http_error_detail(exc, active_settings.api_key)
                suffix = f" Provider detail: {detail}" if detail else ""
                raise LLMError(
                    "LLM authentication failed (HTTP 401); "
                    f"check LLM_API_KEY and LLM_BASE_URL.{suffix}"
                ) from exc
            if code == 403:
                detail = _extract_http_error_detail(exc, active_settings.api_key)
                suffix = f" Provider detail: {detail}" if detail else ""
                raise LLMError(
                    "LLM request forbidden (HTTP 403); check API key permissions, "
                    f"model access (LLM_MODEL), and LLM_BASE_URL.{suffix}"
                ) from exc
            if code == 404:
                detail = _extract_http_error_detail(exc, active_settings.api_key)
                suffix = f" Provider detail: {detail}" if detail else ""
                raise LLMError(
                    "LLM endpoint not found (HTTP 404); "
                    f"check LLM_BASE_URL and LLM_MODEL.{suffix}"
                ) from exc

            if code == 429:
                detail = _extract_http_error_detail(exc, active_settings.api_key)
                if _is_quota_exhausted(detail, exc.headers):
                    suffix = f": {detail}" if detail else ""
                    raise QuotaExhaustedError(
                        f"LLM quota exhausted (HTTP 429); stopping without retrying{suffix}"
                    ) from exc
                if attempt < max_retries:
                    delay = _compute_retry_delay(attempt, exc.headers)
                    LOGGER.warning(
                        "Transient LLM HTTP %d (attempt %d/%d); retrying in %.1fs",
                        code,
                        attempt + 1,
                        max_retries + 1,
                        delay,
                    )
                    sleep_fn(delay)
                    attempt += 1
                    continue
                suffix = f": {detail}" if detail else ""
                raise LLMError(f"LLM request failed with HTTP {code}{suffix}") from exc

            if 500 <= code < 600 and attempt < max_retries:
                delay = _compute_retry_delay(attempt, exc.headers)
                LOGGER.warning(
                    "Transient LLM HTTP %d (attempt %d/%d); retrying in %.1fs",
                    code,
                    attempt + 1,
                    max_retries + 1,
                    delay,
                )
                sleep_fn(delay)
                attempt += 1
                continue

            detail = _extract_http_error_detail(exc, active_settings.api_key)
            suffix = f": {detail}" if detail else ""
            raise LLMError(f"LLM request failed with HTTP {code}{suffix}") from exc

        except (TimeoutError, urllib.error.URLError) as exc:
            if attempt < max_retries:
                delay = _compute_retry_delay(attempt, None)
                LOGGER.warning(
                    "LLM transport/timeout error (%s, attempt %d/%d); retrying in %.1fs",
                    type(exc).__name__,
                    attempt + 1,
                    max_retries + 1,
                    delay,
                )
                sleep_fn(delay)
                attempt += 1
                continue

            safe_reason = _sanitize_error_detail(str(exc), active_settings.api_key)
            raise LLMError(
                f"LLM request failed after {attempt + 1} attempts: {safe_reason}"
            ) from exc
