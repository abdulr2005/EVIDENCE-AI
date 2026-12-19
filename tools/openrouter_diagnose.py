"""Diagnose OpenRouter HTTP errors with full response bodies (secrets redacted).

Usage:
    .\\.venv\\Scripts\\python.exe tools\openrouter_diagnose.py [model]

Reads OPENROUTER_API_KEY / OPENROUTER_MODEL from the environment (.env via
dotenv). Never prints the API key; only a short fingerprint is shown.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import requests  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

SECRET_RE = re.compile(r"sk-[A-Za-z0-9_\-]+")


def redact(text: str) -> str:
    return SECRET_RE.sub("sk-***REDACTED***", text)


def fingerprint(value: str | None) -> str:
    if not value:
        return "(unset)"
    return f"len={len(value)} sha256={__import__('hashlib').sha256(value.encode()).hexdigest()[:8]}"


def main() -> int:
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("OPENROUTER_API_KEY")
    model = sys.argv[1] if len(sys.argv) > 1 else os.getenv("OPENROUTER_MODEL", "")
    print(f"key fingerprint: {fingerprint(api_key)}")
    print(f"model: {model!r}")
    if not api_key:
        print("ERROR: OPENROUTER_API_KEY is not set.")
        return 2
    if not model:
        print("ERROR: no model specified and OPENROUTER_MODEL is unset.")
        return 2

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly: ok"}],
        "max_tokens": 16,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "EVIDENCE-AI/2.0 diagnose",
    }
    print("request payload (redacted):")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    try:
        response = requests.post(BASE_URL, json=payload, headers=headers, timeout=30)
    except requests.RequestException as exc:
        print(f"transport error: {type(exc).__name__}: {redact(str(exc))}")
        return 1

    print(f"HTTP status: {response.status_code}")
    print("response headers (selected):")
    for name in ("x-request-id", "retry-after", "x-ratelimit-limit", "x-ratelimit-remaining"):
        value = response.headers.get(name)
        if value:
            print(f"  {name}: {value}")
    body = response.text or ""
    print("response body (redacted, up to 4000 chars):")
    print(redact(body[:4000]))
    try:
        parsed = response.json()
        error = parsed.get("error") if isinstance(parsed, dict) else None
        if error:
            print("parsed error object:")
            print(json.dumps(error, ensure_ascii=False, indent=2)[:2000])
    except ValueError:
        pass
    return 0 if response.status_code == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
