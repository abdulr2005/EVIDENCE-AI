"""One-shot live end-to-end check of the local agent stack (manual verification).

Loads the configured agent, runs one short question through
retrieve -> generate, and prints a compact summary. Requires network access
and a configured OPENROUTER_API_KEY; not part of the automated test suite.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.agent import get_agent, run_research_query  # noqa: E402

QUESTION = "What are shape memory polymers used for in additive manufacturing?"


def main() -> int:
    agent = get_agent()
    result = run_research_query(agent, QUESTION)
    report = str(result.get("final_report") or "")
    sources = list(result.get("sources") or [])
    errors = list(result.get("errors") or [])
    print(f"answer_chars={len(report)}")
    print(f"sources={len(sources)}")
    print(f"errors={len(errors)}")
    for source in sources[:3]:
        print(
            "  - "
            + str(source.get("title") or source.get("doc_id") or "?")[:90]
            + f" | p.{source.get('page_number') or source.get('page') or '-'}"
        )
    print("answer_preview:")
    print(report[:400])
    return 0 if report else 1


if __name__ == "__main__":
    raise SystemExit(main())
