"""Manual smoke test: render every routed page of the real app.py via AppTest.

Runs each page under both Light and Dark Mode and checks that the active
palette is injected and the page renders without exceptions.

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

THEMES = {
    "light": ("#F2F6F9", "--action: #D6B77C"),
    "dark": ("#111820", "--primary: #D6B77C"),
}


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
    for theme, (background_marker, accent_marker) in THEMES.items():
        print(f"--- {theme} mode ---")
        for page_key, markers in PAGES:
            started = time.perf_counter()
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
            app.session_state["current_page"] = page_key
            app.session_state["theme"] = theme
            try:
                app.run()
            except Exception as exc:  # noqa: BLE001
                print(f"[FAIL] {theme}/{page_key}: AppTest crashed: {exc!r}")
                failures += 1
                continue
            elapsed = time.perf_counter() - started
            if app.exception:
                print(f"[FAIL] {theme}/{page_key}: exception(s) rendered:")
                for exc in app.exception:
                    print(f"    {exc.value}")
                failures += 1
                continue
            rendered = collect_markdown(app)
            missing = [m for m in markers if m not in rendered]
            if background_marker not in rendered or accent_marker not in rendered:
                print(
                    f"[FAIL] {theme}/{page_key}: active palette CSS not found "
                    f"(expected {background_marker!r} and {accent_marker!r})"
                )
                failures += 1
                continue
            status = "OK" if not missing else f"WARN (markers not found: {missing})"
            print(f"[{status}] {theme}/{page_key} rendered in {elapsed:.1f}s")
    print()
    if failures:
        print(f"SMOKE TEST FAILED: {failures} page/theme combination(s) failed.")
        return 1
    print("SMOKE TEST PASSED: all pages rendered without exceptions in both themes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
