"""User-safe OpenRouter generation error handling.

Converts provider/SDK exceptions into short, actionable, redacted messages and
provides bounded retry helpers. This module never prints or returns the API
key, the Authorization header, or other credential material: any ``sk-...``
token found in an error body is scrubbed before a message is produced.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Callable, Optional

MAX_RETRY_ATTEMPTS = 3  # 1 initial attempt + 2 bounded retries
MAX_RETRY_DELAY_SECONDS = 10.0
BASE_BACKOFF_SECONDS = 1.0
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}

_SECRET_RE = re.compile(r"sk-[A-Za-z0-9_\-]{4,}")
_WHITESPACE_RE = re.compile(r"\s+")


def redact_secrets(text: Any) -> str:
    """Return text with anything resembling an API key replaced."""
    return _SECRET_RE.sub("sk-***REDACTED***", str(text or ""))


def reasoning_control_body() -> dict[str, Any]:
    """Return OpenRouter request options that keep visible answer tokens flowing.

    The free router can select reasoning-only models that consume the bounded
    completion budget on hidden reasoning and return empty ``content``. Asking
    OpenRouter to disable hidden reasoning keeps the generated answer visible
    within the existing ``GENERATION_MAX_TOKENS`` budget without changing the
    model or raising the token limit. Set ``GENERATION_DISABLE_REASONING=false``
    to opt out.
    """
    raw = str(os.getenv("GENERATION_DISABLE_REASONING", "true")).strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return {}
    return {"reasoning": {"enabled": False}}


def _clip(text: Any, limit: int = 240) -> str:
    cleaned = _WHITESPACE_RE.sub(" ", redact_secrets(text)).strip()
    if len(cleaned) > limit:
        cleaned = cleaned[: limit - 1].rstrip() + "…"
    return cleaned


def extract_status_code(exc: BaseException) -> Optional[int]:
    for attribute in ("status_code", "http_status"):
        value = getattr(exc, attribute, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def _response_text(exc: BaseException) -> str:
    response = getattr(exc, "response", None)
    if response is None:
        return ""
    try:
        text = response.text
    except Exception:
        return ""
    return text if isinstance(text, str) else ""


def extract_error_payload(exc: BaseException) -> dict[str, Any]:
    """Extract provider error details without credentials.

    Returns ``{"message", "code", "provider", "detail", "raw"}`` where values
    are clipped and redacted. Missing pieces stay empty.
    """
    details: dict[str, Any] = {
        "message": "",
        "code": None,
        "provider": "",
        "detail": "",
        "raw": "",
    }
    body_text = _response_text(exc)
    parsed: Any = None
    if body_text:
        try:
            parsed = json.loads(body_text)
        except ValueError:
            parsed = None
    if isinstance(parsed, dict):
        error = parsed.get("error")
        if isinstance(error, dict):
            details["message"] = _clip(error.get("message"))
            if isinstance(error.get("code"), int):
                details["code"] = error["code"]
            metadata = error.get("metadata")
            if isinstance(metadata, dict):
                details["provider"] = _clip(metadata.get("provider_name"), 60)
                raw = metadata.get("raw")
                if isinstance(raw, str) and raw.strip():
                    details["raw"] = _clip(raw, 300)
                    try:
                        raw_parsed = json.loads(raw)
                    except ValueError:
                        raw_parsed = None
                    if isinstance(raw_parsed, dict):
                        detail = raw_parsed.get("detail") or raw_parsed.get("title")
                        details["detail"] = _clip(detail, 200)
        elif isinstance(parsed.get("message"), str):
            details["message"] = _clip(parsed.get("message"))
    if not details["message"]:
        details["message"] = _clip(str(exc), 240)
    return details


def extract_retry_after(exc: BaseException) -> Optional[float]:
    """Return Retry-After seconds from the response headers, when present."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    try:
        raw = headers.get("retry-after") or headers.get("Retry-After")
    except Exception:
        return None
    if raw is None:
        return None
    try:
        seconds = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if seconds < 0:
        return None
    return min(seconds, MAX_RETRY_DELAY_SECONDS)


def is_retryable_generation_error(exc: BaseException) -> bool:
    """True for transient conditions worth a bounded retry."""
    status = extract_status_code(exc)
    if status in RETRYABLE_STATUS_CODES:
        return True
    name = type(exc).__name__
    if name in {"APITimeoutError", "APIConnectionError", "ConnectError", "ReadTimeout", "ConnectTimeout"}:
        return True
    # Some SDK versions wrap timeouts without a distinct class name.
    return "timeout" in str(name).lower()


def retry_delay_seconds(exc: BaseException, attempt: int) -> float:
    """Bounded delay honoring Retry-After, else exponential backoff."""
    retry_after = extract_retry_after(exc)
    if retry_after is not None:
        return retry_after
    delay = BASE_BACKOFF_SECONDS * (2 ** max(attempt, 0))
    return min(delay, MAX_RETRY_DELAY_SECONDS)


def _status_hint(status: Optional[int], provider: str) -> str:
    provider_note = f", provider: {provider}" if provider else ""
    if status == 400:
        return (
            f"The model provider rejected the request (HTTP 400{provider_note}). "
            "This usually means the selected model is temporarily unavailable upstream. "
            "Retry shortly or switch OPENROUTER_MODEL (for example to the free router "
            "'openrouter/free')."
        )
    if status == 401:
        return "OpenRouter rejected the API key (HTTP 401). Verify OPENROUTER_API_KEY in the local .env file."
    if status == 402:
        return (
            "OpenRouter reported insufficient credits (HTTP 402). Add credits or use a free model "
            "such as 'openrouter/free'."
        )
    if status == 403:
        return "OpenRouter denied access to this model (HTTP 403). Check the model ID and account permissions."
    if status == 404:
        return "OpenRouter could not find the configured model (HTTP 404). Check OPENROUTER_MODEL."
    if status == 408:
        return "The model provider timed out the request (HTTP 408)."
    if status == 429:
        return (
            "OpenRouter rate limit reached (HTTP 429). Bounded retries were attempted; "
            "wait briefly before retrying or switch OPENROUTER_MODEL."
        )
    if status is not None and 500 <= status < 600:
        return (
            f"OpenRouter or the upstream provider returned a server error (HTTP {status}{provider_note}). "
            "This is usually temporary; bounded retries were attempted."
        )
    return ""


def format_generation_error(exc: BaseException, *, model: str = "") -> str:
    """Build a short, actionable, credential-free generation error message."""
    status = extract_status_code(exc)
    payload = extract_error_payload(exc)
    model_note = f" (model: {model})" if model else ""
    payload_message = str(payload.get("message") or "")
    payload_lower = payload_message.lower()

    if status == 400 and (
        "not a valid model" in payload_lower
        or "invalid model" in payload_lower
        or "model not found" in payload_lower
    ):
        detail = payload_message or "the configured model ID was rejected"
        return (
            f"OpenRouter rejected the configured model ID{model_note}: {detail}. "
            "Check OPENROUTER_MODEL in the local .env file."
        )

    if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():
        return (
            f"The generation request timed out{model_note}. The provider did not respond in time; "
            "please retry."
        )

    hint = _status_hint(status, str(payload.get("provider") or ""))
    if hint:
        message = hint
        if model and f"model: {model}" not in message:
            message += f" (model: {model})"
        detail = payload.get("detail") or payload.get("message")
        if detail and detail.lower() not in message.lower():
            message += f" Provider detail: {detail}"
        return message

    if status is None and "connection" in type(exc).__name__.lower():
        return (
            f"Could not reach OpenRouter{model_note}. Check the network connection and retry."
        )

    message = payload.get("message") or type(exc).__name__
    return f"Answer generation failed{model_note}: {message}"


class EmptyGenerationError(RuntimeError):
    """Internal marker: the provider completed without visible content.

    Reasoning models can exhaust the completion budget before emitting an
    answer; a bounded re-request through the router usually lands on a route
    that produces content.
    """


def _deadline_expired(deadline: Optional[float]) -> bool:
    return deadline is not None and time.monotonic() >= deadline


def complete_with_bounded_retries(
    operation: Callable[[], Any],
    *,
    max_attempts: int = MAX_RETRY_ATTEMPTS,
    sleep: Callable[[float], None] = time.sleep,
    on_retry: Optional[Callable[[BaseException, float, int], None]] = None,
    retry_on_empty: bool = False,
    is_empty: Optional[Callable[[Any], bool]] = None,
    deadline: Optional[float] = None,
) -> Any:
    """Run ``operation`` with bounded retries for transient failures.

    ``deadline`` (a ``time.monotonic`` value) bounds the total wall-clock time
    spent retrying: once it expires no further attempt is started, so a slow
    or empty reasoning-model completion cannot spin indefinitely.
    """
    attempts = max(1, int(max_attempts))
    last_result: Optional[Any] = None
    for attempt in range(attempts):
        if _deadline_expired(deadline):
            if last_result is not None:
                return last_result
            raise TimeoutError("Generation deadline exceeded before a successful completion.")
        try:
            result = operation()
        except Exception as exc:
            if attempt + 1 >= attempts or not is_retryable_generation_error(exc):
                raise
            if _deadline_expired(deadline):
                raise
            delay = retry_delay_seconds(exc, attempt)
            if on_retry is not None:
                try:
                    on_retry(exc, delay, attempt + 1)
                except Exception:
                    pass
            sleep(delay)
            continue
        last_result = result
        if (
            retry_on_empty
            and is_empty is not None
            and is_empty(result)
            and attempt + 1 < attempts
        ):
            if _deadline_expired(deadline):
                return last_result
            delay = min(BASE_BACKOFF_SECONDS * (2 ** attempt), MAX_RETRY_DELAY_SECONDS)
            if on_retry is not None:
                try:
                    on_retry(EmptyGenerationError("provider returned empty content"), delay, attempt + 1)
                except Exception:
                    pass
            sleep(delay)
            continue
        return result
    raise RuntimeError("retry loop exhausted")  # pragma: no cover - unreachable


def stream_text_with_bounded_retries(
    create_stream: Callable[[], Any],
    extract_text: Callable[[Any], str],
    *,
    max_attempts: int = MAX_RETRY_ATTEMPTS,
    sleep: Callable[[float], None] = time.sleep,
    on_retry: Optional[Callable[[BaseException, float, int], None]] = None,
    retry_on_empty: bool = False,
    deadline: Optional[float] = None,
):
    """Yield streamed text; retry the whole stream only before any token.

    Once a token has been yielded a retry could duplicate output, so the error
    is re-raised for the caller to surface (the partial answer is preserved).
    When ``retry_on_empty`` is set, a stream that completes with zero visible
    tokens is re-requested within the same bounded attempt budget.

    ``deadline`` (a ``time.monotonic`` value) bounds the total wall-clock time
    spent retrying: once it expires no further stream attempt is started.
    """
    attempts = max(1, int(max_attempts))
    last_error: Optional[BaseException] = None
    for attempt in range(attempts):
        if _deadline_expired(deadline):
            if last_error is not None:
                raise last_error
            return
        yielded_any = False
        completed = False
        try:
            for chunk in create_stream():
                text = extract_text(chunk)
                if text:
                    yielded_any = True
                    yield text
            completed = True
        except Exception as exc:
            last_error = exc
            if yielded_any or attempt + 1 >= attempts or not is_retryable_generation_error(exc):
                raise
            if _deadline_expired(deadline):
                raise
            delay = retry_delay_seconds(exc, attempt)
            if on_retry is not None:
                try:
                    on_retry(exc, delay, attempt + 1)
                except Exception:
                    pass
            sleep(delay)
            continue
        if completed and not yielded_any and retry_on_empty and attempt + 1 < attempts:
            if _deadline_expired(deadline):
                return
            delay = min(BASE_BACKOFF_SECONDS * (2 ** attempt), MAX_RETRY_DELAY_SECONDS)
            if on_retry is not None:
                try:
                    on_retry(EmptyGenerationError("provider returned empty content"), delay, attempt + 1)
                except Exception:
                    pass
            sleep(delay)
            continue
        return
    if last_error is not None:  # pragma: no cover - unreachable
        raise last_error


__all__ = [
    "EmptyGenerationError",
    "MAX_RETRY_ATTEMPTS",
    "MAX_RETRY_DELAY_SECONDS",
    "RETRYABLE_STATUS_CODES",
    "complete_with_bounded_retries",
    "extract_error_payload",
    "extract_retry_after",
    "extract_status_code",
    "format_generation_error",
    "is_retryable_generation_error",
    "redact_secrets",
    "reasoning_control_body",
    "retry_delay_seconds",
    "stream_text_with_bounded_retries",
]
