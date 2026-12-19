"""Manual smoke test: render every routed page of the real app.py via AppTest.

Run from the repository root:
    .\\.venv\\Scripts\\python.exe tools\\smoke_test_pages.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES = [
    ("workspace", ["Research Workspace", "workspace"]),
    ("research_assistant", ["Research Assistant"]),
    ("explore_library", ["Literature Explorer"]),
    ("claim_verification", ["Claim Verification"]),
    ("review_research", ["Review My Research"]),
    ("external_research", ["External Research"]),
    ("settings", ["Settings"]),
    ("paper_details", ["Paper Details"]),
]


def collect_markdown(app) -> str:
    chunks = []
    for element in app.markdown:
        value = getattr(element, "value", "")
        if isinstance(value, str):
            chunks.append(value)
    for element in app.caption:
        value = getattr(element, "value", "")
        if isinstance(value, str):
            chunks.append(value)
    return "\n".join(chunks)


def main() -> int:
    failures = 0
    for page_key, markers in PAGES:
        started = time.perf_counter()
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
        app.session_state["current_page"] = page_key
        try:
            app.run()
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] {page_key}: AppTest crashed: {exc!r}")
            failures += 1
            continue
        elapsed = time.perf_counter() - started
        if app.exception:
            print(f"[FAIL] {page_key}: exception(s) rendered:")
            for exc in app.exception:
                print(f"    {exc.value}")
            failures += 1
            continue
        rendered = collect_markdown(app)
        missing = [m for m in markers if m not in rendered]
        # Titles also appear in the sidebar; treat missing title markers as a warning only
        status = "OK"
        if missing:
            status = f"WARN (markers not found in markdown: {missing})"
        print(f"[{status}] {page_key} rendered in {elapsed:.1f}s")
    print()
    if failures:
        print(f"SMOKE TEST FAILED: {failures} page(s) raised exceptions.")
        return 1
    print("SMOKE TEST PASSED: all pages rendered without exceptions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
