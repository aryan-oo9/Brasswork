"""Tests for U4.3 OpenAI-compatible HTTP client using a fake transport."""

from email.message import Message
import io
import json
import logging
import urllib.error
import urllib.request

import pytest

from brasswork.config import LLMSettings
from brasswork.llm_client import (
    DEFAULT_USER_AGENT,
    LLMError,
    MAX_RETRIES,
    QuotaExhaustedError,
    _build_request,
    chat,
)


def _http_error(
    code: int,
    *,
    headers: dict[str, str] | None = None,
    url: str = "https://api.example.com/v1/chat/completions",
    body: bytes = b"{}",
) -> urllib.error.HTTPError:
    """Create a urllib HTTPError without making any network call."""
    msg = Message()
    for k, v in (headers or {}).items():
        msg[k] = v
    return urllib.error.HTTPError(
        url=url,
        code=code,
        msg=f"HTTP {code}",
        hdrs=msg,
        fp=io.BytesIO(body),
    )


def _ok_body(content: str) -> bytes:
    return json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")


def test_chat_success_joins_url_and_sends_expected_headers_and_body() -> None:
    """Trailing slashes are stripped; Bearer header, model, messages, temp=0 sent."""
    settings = LLMSettings(
        base_url="https://api.example.com/v1///",
        model="gpt-4o-mini",
        api_key="sk-fake-secret-999",
        timeout=45.0,
    )
    messages = [
        {"role": "system", "content": "Draft only."},
        {"role": "user", "content": '{"experience": "wood"}'},
    ]
    captured: dict[str, object] = {}

    def fake_transport(
        request: urllib.request.Request, timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        captured["url"] = request.full_url
        captured["method"] = request.get_method()
        captured["headers"] = {k.casefold(): v for k, v in request.header_items()}
        captured["body"] = json.loads(request.data.decode("utf-8"))  # type: ignore[union-attr]
        captured["timeout"] = timeout
        return 200, {}, _ok_body('{"tags": ["woodworking"]}')

    reply = chat(messages, settings, transport=fake_transport)

    assert reply == '{"tags": ["woodworking"]}'
    assert captured["url"] == "https://api.example.com/v1/chat/completions"
    assert captured["method"] == "POST"
    assert captured["timeout"] == 45.0
    assert captured["headers"] == {
        "authorization": "Bearer sk-fake-secret-999",
        "content-type": "application/json",
        "user-agent": DEFAULT_USER_AGENT,
    }
    assert captured["body"] == {
        "model": "gpt-4o-mini",
        "messages": messages,
        "temperature": 0,
    }


def test_chat_reads_settings_from_env_when_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """chat(messages) uses load_llm_settings() when settings is omitted."""
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1/")
    monkeypatch.setenv("LLM_MODEL", "qwen2.5:3b-instruct")
    monkeypatch.setenv("LLM_API_KEY", "ollama")

    seen: list[str] = []

    def fake_transport(
        request: urllib.request.Request, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        seen.append(request.full_url)
        return 200, {}, _ok_body("ok")

    assert chat([{"role": "user", "content": "hi"}], transport=fake_transport) == "ok"
    assert seen == ["http://localhost:11434/v1/chat/completions"]


def test_chat_429_with_retry_after_then_success(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """HTTP 429 retries with Retry-After respected and succeeds on subsequent call."""
    settings = LLMSettings("https://api.example.com/v1", "m", "sk-secret-key")
    calls = 0
    sleeps: list[float] = []

    def fake_transport(
        _req: urllib.request.Request, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _http_error(429, headers={"Retry-After": "3"})
        return 200, {}, _ok_body("recovered")

    with caplog.at_level(logging.WARNING):
        reply = chat(
            [{"role": "user", "content": "hi"}],
            settings,
            sleep_fn=sleeps.append,
            transport=fake_transport,
        )

    assert reply == "recovered"
    assert calls == 2
    assert sleeps == [3.0]
    assert "sk-secret-key" not in caplog.text


def test_chat_5xx_retries_up_to_max_retries_with_growing_delay() -> None:
    """5xx errors retry up to MAX_RETRIES with growing delay, never indefinitely."""
    settings = LLMSettings("https://api.example.com/v1", "m", "sk-secret-key")
    calls = 0
    sleeps: list[float] = []

    def always_503(
        _req: urllib.request.Request, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        nonlocal calls
        calls += 1
        raise _http_error(503)

    with pytest.raises(LLMError, match="HTTP 503"):
        chat(
            [{"role": "user", "content": "hi"}],
            settings,
            sleep_fn=sleeps.append,
            transport=always_503,
        )

    assert calls == MAX_RETRIES + 1
    assert sleeps == [1.0, 2.0, 4.0]


@pytest.mark.parametrize("code", [401, 403, 404])
def test_chat_auth_and_not_found_fail_immediately_without_leaking_key(
    code: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """401/403/404 stop on first call without retrying and never expose the API key."""
    secret = "sk-super-secret-value-xyz"
    settings = LLMSettings("https://api.example.com/v1", "m", secret)
    calls = 0
    sleeps: list[float] = []

    def fail_immediately(
        _req: urllib.request.Request, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        nonlocal calls
        calls += 1
        raise _http_error(code)

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(LLMError) as exc_info:
            chat(
                [{"role": "user", "content": "hi"}],
                settings,
                sleep_fn=sleeps.append,
                transport=fail_immediately,
            )

    assert calls == 1
    assert sleeps == []
    assert str(code) in str(exc_info.value)
    assert secret not in str(exc_info.value)
    assert secret not in caplog.text


def test_chat_timeout_retries_and_scrubs_secret() -> None:
    """TimeoutError retries up to max_retries then raises LLMError without secret."""
    secret = "sk-timeout-secret"
    settings = LLMSettings("https://api.example.com/v1", "m", secret)
    calls = 0
    sleeps: list[float] = []

    def always_timeout(
        _req: urllib.request.Request, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        nonlocal calls
        calls += 1
        raise TimeoutError(f"timed out using {secret}")

    with pytest.raises(LLMError) as exc_info:
        chat(
            [{"role": "user", "content": "hi"}],
            settings,
            max_retries=2,
            sleep_fn=sleeps.append,
            transport=always_timeout,
        )

    assert calls == 3
    assert sleeps == [1.0, 2.0]
    assert secret not in str(exc_info.value)


def test_chat_response_format_400_fallback_retries_once() -> None:
    """If response_format triggers HTTP 400, client retries once without it."""
    settings = LLMSettings("https://api.example.com/v1", "m", "k")
    bodies: list[dict[str, object]] = []

    def transport(
        req: urllib.request.Request, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        body = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
        bodies.append(body)
        if "response_format" in body:
            raise _http_error(400)
        return 200, {}, _ok_body("plain ok")

    reply = chat(
        [{"role": "user", "content": "hi"}],
        settings,
        response_format={"type": "json_object"},
        transport=transport,
    )

    assert reply == "plain ok"
    assert len(bodies) == 2
    assert "response_format" in bodies[0]
    assert "response_format" not in bodies[1]


@pytest.mark.parametrize(
    "bad_body",
    [
        b"not json at all",
        b'["array", "not", "object"]',
        b"{}",
        b'{"choices": []}',
        b'{"choices": ["not-dict"]}',
        b'{"choices": [{}]}',
        b'{"choices": [{"message": {}}]}',
        b'{"choices": [{"message": {"content": "   "}}]}',
        b'{"choices": [{"message": {"content": null}}]}',
    ],
)
def test_chat_malformed_or_empty_response_raises_llm_error(bad_body: bytes) -> None:
    """Non-JSON, missing choices/message, or empty content raise LLMError."""
    settings = LLMSettings("https://api.example.com/v1", "m", "k")

    def transport(
        _req: urllib.request.Request, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        return 200, {}, bad_body

    with pytest.raises(LLMError):
        chat([{"role": "user", "content": "hi"}], settings, transport=transport)


def test_chat_groq_model_permission_403_surfaces_sanitized_code_and_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Groq 403 model-permission JSON body surfaces diagnostic detail without leaking secrets."""
    secret = "gsk_super_secret_token_98765"
    settings = LLMSettings("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile", secret)
    calls = 0
    sleeps: list[float] = []

    groq_error_body = json.dumps(
        {
            "error": {
                "message": (
                    f"Model `llama-3.3-70b-versatile` is not permitted for this project; "
                    f"Authorization: Bearer {secret}"
                ),
                "type": "permissions_error",
                "code": "model_not_permitted",
            }
        }
    ).encode("utf-8")

    def fake_transport(
        _req: urllib.request.Request, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        nonlocal calls
        calls += 1
        raise _http_error(403, body=groq_error_body)

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(LLMError) as exc_info:
            chat(
                [{"role": "user", "content": "hi"}],
                settings,
                sleep_fn=sleeps.append,
                transport=fake_transport,
            )

    err_text = str(exc_info.value)
    assert calls == 1
    assert sleeps == []
    assert "HTTP 403" in err_text
    assert "[code=model_not_permitted]" in err_text
    assert "not permitted for this project" in err_text
    assert secret not in err_text
    assert "[REDACTED]" in err_text
    assert secret not in caplog.text


@pytest.mark.parametrize(
    ("body", "expected_fragment"),
    [
        (b"{}", "model access (LLM_MODEL)"),
        (b"<html><body><h1>403 Forbidden</h1><p>Access denied by edge proxy.</p></body></html>", "Access denied by edge proxy."),
    ],
)
def test_chat_generic_403_handles_empty_or_html_body_safely(
    body: bytes,
    expected_fragment: str,
) -> None:
    """Generic 403 (empty JSON or HTML WAF response) fails immediately with clear message."""
    secret = "gsk_another_secret_token_4321"
    settings = LLMSettings("https://api.groq.com/openai/v1", "m", secret)
    calls = 0

    def fake_transport(
        _req: urllib.request.Request, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        nonlocal calls
        calls += 1
        raise _http_error(403, body=body)

    with pytest.raises(LLMError) as exc_info:
        chat(
            [{"role": "user", "content": "hi"}],
            settings,
            sleep_fn=lambda _d: None,
            transport=fake_transport,
        )

    err_text = str(exc_info.value)
    assert calls == 1
    assert "HTTP 403" in err_text
    assert expected_fragment in err_text
    assert "<html>" not in err_text
    assert secret not in err_text


def test_build_request_sets_descriptive_user_agent_and_preserves_headers() -> None:
    """Requests send descriptive Brasswork User-Agent instead of default Python-urllib."""
    settings = LLMSettings("https://api.groq.com/openai/v1", "openai/gpt-oss-20b", "sk-test")
    req = _build_request(
        "https://api.groq.com/openai/v1/chat/completions",
        settings,
        [{"role": "user", "content": "hi"}],
        None,
    )
    headers = {k.casefold(): v for k, v in req.header_items()}
    assert headers["user-agent"] == "Brasswork/0.1.0"
    assert "python-urllib" not in headers["user-agent"].casefold()
    assert headers["authorization"] == "Bearer sk-test"
    assert headers["content-type"] == "application/json"


@pytest.mark.parametrize(
    "quota_payload",
    [
        {
            "error": {
                "message": (
                    "Rate limit reached for model `openai/gpt-oss-20b` on tokens per day (TPD): "
                    "Limit 200000, Used 198445, Requested 1911. Please try again in 14m30s."
                ),
                "type": "tokens",
                "code": "rate_limit_exceeded",
            }
        },
        {
            "error": {
                "message": "You exceeded your current quota, please check your plan and billing details.",
                "type": "insufficient_quota",
                "code": "insufficient_quota",
            }
        },
    ],
)
def test_chat_429_quota_exhausted_fails_immediately_without_retrying(
    quota_payload: dict[str, object],
) -> None:
    """Daily/account quota 429 raises QuotaExhaustedError on first attempt without sleeping."""
    secret = "gsk_quota_secret_12345"
    settings = LLMSettings("https://api.groq.com/openai/v1", "openai/gpt-oss-20b", secret)
    calls = 0
    sleeps: list[float] = []

    def fail_quota(
        _req: urllib.request.Request, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        nonlocal calls
        calls += 1
        raise _http_error(
            429,
            headers={"Retry-After": "12"},
            body=json.dumps(quota_payload).encode("utf-8"),
        )

    with pytest.raises(QuotaExhaustedError) as exc_info:
        chat(
            [{"role": "user", "content": "hi"}],
            settings,
            sleep_fn=sleeps.append,
            transport=fail_quota,
        )

    assert calls == 1
    assert sleeps == []
    assert "quota exhausted" in str(exc_info.value).lower()
    assert secret not in str(exc_info.value)
