"""Live error-handling checks: 400, 404, timeout, and malformed JSON fallback.

Uses the real OpenRouter endpoint with the configured key. Never prints the
key; all error text passes through the redacting formatters.

Usage:
    .\\.venv\\Scripts\\python.exe tools\\live_error_handling_check.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from openai import OpenAI  # noqa: E402

from app.services.generation_errors import format_generation_error  # noqa: E402
from app.services.response_schema import build_structured_response  # noqa: E402

RESULTS: list[tuple[str, str, str]] = []


def record(name: str, status: str, detail: str) -> None:
    RESULTS.append((name, status, detail))
    print(f"[{status}] {name}: {detail}", flush=True)


def _client(timeout: float = 30.0) -> OpenAI:
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        timeout=timeout,
    )


MESSAGES = [{"role": "user", "content": "Reply with exactly: ok"}]


def main() -> int:
    # 1) Provider-unavailable / degraded model (live HTTP 400)
    try:
        client = _client()
        client.chat.completions.create(
            model="nvidia/nemotron-3-ultra-550b-a55b:free",
            messages=MESSAGES,
            max_tokens=16,
        )
        record("http_400_provider_degraded", "BLOCKED", "expected HTTP 400 but the call succeeded")
    except Exception as exc:  # noqa: BLE001
        message = format_generation_error(exc, model="nvidia/nemotron-3-ultra-550b-a55b:free")
        status = "PASS" if "HTTP 400" in message and "sk-" not in message else "BLOCKED"
        record("http_400_provider_degraded", status, message[:220])

    # 2) Unknown model (live; OpenRouter returns HTTP 400 "not a valid model ID")
    try:
        client = _client()
        client.chat.completions.create(
            model="definitely/not-a-real-model-xyz",
            messages=MESSAGES,
            max_tokens=16,
        )
        record("invalid_model_id_handling", "BLOCKED", "expected an error but the call succeeded")
    except Exception as exc:  # noqa: BLE001
        message = format_generation_error(exc, model="definitely/not-a-real-model-xyz")
        status = (
            "PASS"
            if ("not a valid model" in message or "OPENROUTER_MODEL" in message)
            else "BLOCKED"
        )
        record("invalid_model_id_handling", status, message[:220])

    # 3) Transport timeout (live with an extremely small timeout)
    try:
        client = _client(timeout=0.001)
        client.chat.completions.create(
            model=os.getenv("OPENROUTER_MODEL", "openrouter/free"),
            messages=MESSAGES,
            max_tokens=16,
        )
        record("timeout_handling", "BLOCKED", "expected a timeout but the call succeeded")
    except Exception as exc:  # noqa: BLE001
        message = format_generation_error(exc)
        status = "PASS" if ("timed out" in message.lower() or "timeout" in message.lower()) else "BLOCKED"
        record("timeout_handling", status, message[:220])

    # 4) Live unknown-block-type handling through the production validator
    try:
        client = _client()
        response = client.chat.completions.create(
            model=os.getenv("OPENROUTER_MODEL", "openrouter/free"),
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Return exactly this JSON text and nothing else: "
                        '{"schema_version":"1.0","language":"en","blocks":'
                        '[{"type":"mystery","text":"kept as paragraph"},'
                        '{"type":"table","columns":["a"],"rows":[["1"]]}],"sources":[]}'
                    ),
                }
            ],
            max_tokens=1500,
            temperature=0.0,
        )
        raw = response.choices[0].message.content or ""
        structured = build_structured_response(raw, [{"title": "Paper", "text": "Excerpt"}])
        types = [block.type for block in structured.blocks]
        unknown_degraded = any(
            block.type == "paragraph" and "kept as paragraph" in str(getattr(block, "text", ""))
            for block in structured.blocks
        )
        if not raw.strip():
            record("malformed_block_fallback", "BLOCKED", "model returned no content for the echo prompt")
        else:
            status = "PASS" if unknown_degraded else "BLOCKED"
            record(
                "malformed_block_fallback",
                status,
                f"raw_starts_with_brace={raw.strip().startswith('{')} "
                f"unknown_type_degraded={unknown_degraded} blocks=[{','.join(types)}]",
            )
        print("  raw preview:", raw[:140].replace("\n", " "), flush=True)
    except Exception as exc:  # noqa: BLE001
        message = format_generation_error(exc)
        record("malformed_block_fallback", "BLOCKED", message[:220])

    print()
    passed = sum(1 for _, status, _ in RESULTS if status == "PASS")
    print(f"PASS={passed} BLOCKED={len(RESULTS) - passed}")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
