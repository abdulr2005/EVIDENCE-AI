"""Visual QA capture for the Light Mode redesign with Playwright + Edge.

Requires the app running on http://localhost:8600 (start it first):
    .\\.venv\\Scripts\\python.exe -m streamlit run app.py --server.port 8600 --server.headless true

Saves light-mode screenshots for every page plus Dark Mode regression shots to
screenshots/qa-fixes/.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "screenshots" / "qa-fixes"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "http://localhost:8600"

PAGES = [
    ("Research Workspace", "01-workspace-light"),
    ("Research Assistant", "02-research-assistant-light"),
    ("Research Library", "03-research-library-light"),
    ("Claim Verification", "04-claim-verification-light"),
    ("Review My Research", "05-review-my-research-light"),
    ("External Research", "06-external-research-light"),
    ("Settings", "07-settings-light"),
]


def wait_app(page, timeout_s: int = 90) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            page.goto(BASE, wait_until="domcontentloaded", timeout=15000)
            page.wait_for_selector('[data-testid="stSidebar"]', timeout=15000)
            page.wait_for_timeout(2500)
            return
        except Exception:
            page.wait_for_timeout(2000)
    raise RuntimeError("Streamlit app did not become ready")


def click_nav(page, label: str) -> None:
    page.locator(f'[data-testid="stSidebar"] button:has-text("{label}")').first.click()
    page.wait_for_timeout(2500)


def click_theme_toggle(page) -> str:
    """Click the sidebar theme button; returns the label that was clicked."""
    buttons = page.locator('[data-testid="stSidebar"] button')
    count = buttons.count()
    for index in range(count):
        text = (buttons.nth(index).inner_text() or "").strip()
        if "Dark mode" in text or "Light mode" in text:
            buttons.nth(index).click()
            page.wait_for_timeout(2500)
            return text
    raise RuntimeError("Theme toggle button not found in sidebar")


def send_chat(page, text: str, wait_s: int = 240, early_screenshot: str | None = None) -> bool:
    """Send a chat question, optionally capture the loading state, then wait."""
    chat = page.locator('[data-testid="stChatInput"] textarea').first
    chat.click()
    chat.fill(text)
    chat.press("Enter")
    if early_screenshot:
        page.wait_for_timeout(3500)
        page.screenshot(path=early_screenshot)
    deadline = time.time() + wait_s
    while time.time() < deadline:
        page.wait_for_timeout(3000)
        stop_button = page.locator('[data-testid="stChatInput"] button[aria-label="Stop"]').count()
        assistant_messages = page.locator('[data-testid="stChatMessage"]').count()
        thinking = page.locator(".ra-thinking").count()
        if assistant_messages >= 2 and stop_button == 0 and thinking == 0:
            page.wait_for_timeout(1500)
            return True
    return False


def main() -> int:
    results: list[tuple[str, str]] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        context = browser.new_context(
            viewport={"width": 1440, "height": 900}, device_scale_factor=1
        )
        page = context.new_page()
        wait_app(page)

        for label, slug in PAGES:
            click_nav(page, label)
            path = OUT / f"{slug}-desktop.png"
            page.screenshot(path=str(path), full_page=False)
            results.append((label, str(path)))
            print(f"captured light {label} -> {path.name}", flush=True)

        # Tablet width for the assistant and library.
        page.set_viewport_size({"width": 834, "height": 1112})
        click_nav(page, "Research Assistant")
        page.screenshot(path=str(OUT / "08-assistant-light-tablet.png"))
        results.append(("Assistant tablet", str(OUT / "08-assistant-light-tablet.png")))
        click_nav(page, "Research Library")
        page.screenshot(path=str(OUT / "09-library-light-tablet.png"))
        results.append(("Library tablet", str(OUT / "09-library-light-tablet.png")))
        page.set_viewport_size({"width": 1440, "height": 900})

        # Dark Mode regression: flip the sidebar toggle and recapture two pages.
        clicked = click_theme_toggle(page)
        print(f"toggled theme via button: {clicked}", flush=True)
        click_nav(page, "Research Assistant")
        page.screenshot(path=str(OUT / "10-assistant-dark.png"))
        results.append(("Assistant dark", str(OUT / "10-assistant-dark.png")))
        click_nav(page, "Research Library")
        page.screenshot(path=str(OUT / "11-library-dark.png"))
        results.append(("Library dark", str(OUT / "11-library-dark.png")))

        # Flip back to Light Mode so the final state matches the QA focus.
        click_theme_toggle(page)
        click_nav(page, "Research Assistant")
        page.screenshot(path=str(OUT / "12-assistant-light-restored.png"))
        results.append(("Assistant light restored", str(OUT / "12-assistant-light-restored.png")))

        # Live chat checks (real generation when the API is configured):
        # capture the compact thinking state, the completed English answer,
        # and an Arabic RTL answer.
        click_nav(page, "Research Assistant")
        ok_en = send_chat(
            page,
            "What are shape memory polymers used for in additive manufacturing?",
            early_screenshot=str(OUT / "13-assistant-thinking-light.png"),
        )
        page.screenshot(path=str(OUT / "14-assistant-english-answer-light.png"))
        results.append(("English answer", str(OUT / "14-assistant-english-answer-light.png")))
        results.append(("Thinking state", str(OUT / "13-assistant-thinking-light.png")))
        print(f"english answer captured: {ok_en}", flush=True)

        page.mouse.wheel(0, 6000)
        page.wait_for_timeout(1200)
        page.screenshot(path=str(OUT / "15-assistant-english-sources-light.png"))
        results.append(("English sources", str(OUT / "15-assistant-english-sources-light.png")))

        ok_ar = send_chat(
            page,
            "ما هي استخدامات البوليمرات ذاكرة الشكل في التصنيع الإضافي؟",
            early_screenshot=str(OUT / "16-assistant-thinking-arabic-light.png"),
        )
        page.wait_for_timeout(1000)
        page.mouse.wheel(0, 9000)
        page.wait_for_timeout(1200)
        page.screenshot(path=str(OUT / "17-assistant-arabic-answer-light.png"))
        results.append(("Arabic answer", str(OUT / "17-assistant-arabic-answer-light.png")))
        print(f"arabic answer captured: {ok_ar}", flush=True)

        context.close()
        browser.close()

    print()
    for label, path in results:
        size = Path(path).stat().st_size
        print(f"{label}: {path} ({size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
