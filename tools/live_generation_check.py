"""Live acceptance checks for OpenRouter generation (real key, real retrieval).

Runs the configured agent through English, Arabic, streaming, structured-JSON,
table, code, and citation scenarios and prints a PASS/BLOCKED summary. Never
prints the API key; error messages are redacted by the generation helpers.

Usage:
    .\\.venv\\Scripts\\python.exe tools\\live_generation_check.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.agent import (  # noqa: E402
    get_agent,
    run_research_query,
    run_research_query_stream,
)
from app.services.response_schema import build_structured_response  # noqa: E402

RESULTS: list[tuple[str, str, str]] = []


def record(name: str, status: str, detail: str) -> None:
    RESULTS.append((name, status, detail))
    print(f"[{status}] {name}: {detail}", flush=True)


def describe(answer: str, sources: list[dict], language: str | None = None) -> str:
    response = build_structured_response(answer, sources, language=language)
    types = ",".join(block.type for block in response.blocks)
    return (
        f"chars={len(answer)} sources={len(sources)} "
        f"blocks=[{types}] language={response.language}"
    )


def _looks_failed(answer: str) -> bool:
    lowered = answer[:80].lower()
    return (
        not answer
        or lowered.startswith("answer generation failed")
        or lowered.startswith("the model returned an empty answer")
        or lowered.startswith("the model provider rejected")
        or lowered.startswith("openrouter rate limit")
    )


def main() -> int:
    started = time.time()
    agent = get_agent()

    # 1) English research question (non-streaming)
    try:
        result = run_research_query(
            agent, "What are shape memory polymers used for in additive manufacturing?"
        )
        answer = str(result.get("final_report") or "")
        sources = list(result.get("sources") or [])
        status = "PASS" if not _looks_failed(answer) else "BLOCKED"
        record("english_research_question", status, describe(answer, sources))
        print("  preview:", answer[:200].replace("\n", " "), flush=True)
    except Exception as exc:  # noqa: BLE001
        record("english_research_question", "BLOCKED", f"{type(exc).__name__}: {str(exc)[:200]}")

    # 2) Arabic research question (non-streaming)
    try:
        result = run_research_query(
            agent, "ما هي استخدامات البوليمرات ذاكرة الشكل في التصنيع الإضافي؟"
        )
        answer = str(result.get("final_report") or "")
        sources = list(result.get("sources") or [])
        response = build_structured_response(answer, sources)
        has_arabic = any("\u0600" <= ch <= "\u06FF" for ch in answer)
        status = (
            "PASS"
            if has_arabic and not _looks_failed(answer) and response.language in {"ar", "mixed"}
            else "BLOCKED"
        )
        record("arabic_research_question", status, describe(answer, sources))
        print("  preview:", answer[:200].replace("\n", " "), flush=True)
    except Exception as exc:  # noqa: BLE001
        record("arabic_research_question", "BLOCKED", f"{type(exc).__name__}: {str(exc)[:200]}")

    # 3) Streaming response (English)
    try:
        token_events = 0
        final_result = None
        for event in run_research_query_stream(
            agent, "Summarize evidence about shape memory polymer actuation mechanisms."
        ):
            if event.get("type") == "token":
                token_events += 1
            elif event.get("type") == "final":
                final_result = event.get("result")
        answer = str((final_result or {}).get("final_report") or "")
        sources = list((final_result or {}).get("sources") or [])
        status = "PASS" if token_events > 0 and not _looks_failed(answer) else "BLOCKED"
        record(
            "streaming_response",
            status,
            f"token_events={token_events} " + describe(answer, sources),
        )
    except Exception as exc:  # noqa: BLE001
        record("streaming_response", "BLOCKED", f"{type(exc).__name__}: {str(exc)[:200]}")

    # 4) Structured response with headings and summary (default Markdown flow)
    try:
        result = run_research_query(
            agent,
            "Summarize the evidence on shape memory polymers in additive manufacturing.",
        )
        answer = str(result.get("final_report") or "")
        sources = list(result.get("sources") or [])
        response = build_structured_response(answer, sources)
        types = [block.type for block in response.blocks]
        status = (
            "PASS"
            if "summary" in types and "heading" in types and not _looks_failed(answer)
            else "BLOCKED"
        )
        record("structured_headings_and_summary", status, describe(answer, sources))
    except Exception as exc:  # noqa: BLE001
        record("structured_headings_and_summary", "BLOCKED", f"{type(exc).__name__}: {str(exc)[:200]}")

    # 5) Structured JSON mode through the prompt (opt-in; fallback is acceptable)
    try:
        result = run_research_query(
            agent,
            "List two key findings about shape memory polymers and add one heading.",
            structured_output=True,
        )
        raw = str(result.get("final_report") or "")
        sources = list(result.get("sources") or [])
        looks_json = raw.strip().startswith("{")
        response = build_structured_response(raw, sources)
        types = [block.type for block in response.blocks]
        if looks_json and not _looks_failed(raw):
            record(
                "structured_json_mode",
                "PASS",
                f"json_detected=True validated_blocks=[{','.join(types)}]",
            )
        elif response.blocks and not _looks_failed(raw):
            record(
                "structured_json_mode",
                "PASS",
                f"json_detected=False markdown_fallback blocks=[{','.join(types)}]",
            )
        else:
            record("structured_json_mode", "BLOCKED", f"json_detected={looks_json} empty_or_error")
        print("  raw preview:", raw[:160].replace("\n", " "), flush=True)
    except Exception as exc:  # noqa: BLE001
        record("structured_json_mode", "BLOCKED", f"{type(exc).__name__}: {str(exc)[:200]}")

    # 6) Table response
    try:
        result = run_research_query(
            agent,
            "Compare the retrieved papers in a small Markdown table with columns "
            "for paper and main finding.",
        )
        answer = str(result.get("final_report") or "")
        sources = list(result.get("sources") or [])
        response = build_structured_response(answer, sources)
        has_table = any(block.type == "table" for block in response.blocks)
        record("table_response", "PASS" if has_table else "BLOCKED", describe(answer, sources))
    except Exception as exc:  # noqa: BLE001
        record("table_response", "BLOCKED", f"{type(exc).__name__}: {str(exc)[:200]}")

    # 7) Code response
    try:
        result = run_research_query(
            agent,
            "Write a short Python code example that computes cosine similarity between "
            "two embedding vectors, then note in one sentence how this relates to the "
            "retrieved evidence.",
        )
        answer = str(result.get("final_report") or "")
        sources = list(result.get("sources") or [])
        response = build_structured_response(answer, sources)
        has_code = any(block.type == "code" for block in response.blocks)
        record("code_response", "PASS" if has_code else "BLOCKED", describe(answer, sources))
    except Exception as exc:  # noqa: BLE001
        record("code_response", "BLOCKED", f"{type(exc).__name__}: {str(exc)[:200]}")

    # 8) Sources and citations with stable S-IDs
    try:
        result = run_research_query(agent, "What evidence exists about 4D printing of polymers?")
        answer = str(result.get("final_report") or "")
        sources = list(result.get("sources") or [])
        response = build_structured_response(answer, sources)
        source_ids = [source.source_id for source in response.sources]
        cited = sum(1 for sid in source_ids if f"[{sid}]" in answer)
        status = "PASS" if source_ids and not _looks_failed(answer) else "BLOCKED"
        record(
            "sources_and_citations",
            status,
            f"sources={len(source_ids)} cited_inline={cited} ids={source_ids[:6]}",
        )
    except Exception as exc:  # noqa: BLE001
        record("sources_and_citations", "BLOCKED", f"{type(exc).__name__}: {str(exc)[:200]}")

    elapsed = time.time() - started
    print()
    print(f"live checks finished in {elapsed:.0f}s")
    passed = sum(1 for _, status, _ in RESULTS if status == "PASS")
    print(f"PASS={passed} BLOCKED={len(RESULTS) - passed}")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
