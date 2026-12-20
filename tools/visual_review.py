"""Visual UI review with Playwright + Edge: screenshots of all pages and chat flows.

Requires the app running on http://localhost:8600 (start it first).
Saves screenshots to screenshots/runtime-stabilization/.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(r"C:\Users\abdul\EVIDENCE-AI")
OUT = ROOT / "screenshots" / "runtime-stabilization"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "http://localhost:8600"

PAGES = [
    ("Research Workspace", "01-workspace"),
    ("Research Assistant", "02-research-assistant"),
    ("Research Library", "03-research-library"),
    ("Claim Verification", "04-claim-verification"),
    ("Review My Research", "05-review-my-research"),
    ("External Research", "06-external-research"),
    ("Settings", "07-settings"),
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


def send_chat(page, text: str, wait_s: int = 240) -> bool:
    chat = page.locator('[data-testid="stChatInput"] textarea').first
    chat.click()
    chat.fill(text)
    chat.press("Enter")
    # Wait for a completed assistant message (status widget disappears or sources appear)
    deadline = time.time() + wait_s
    while time.time() < deadline:
        page.wait_for_timeout(4000)
        running = page.locator('[data-testid="stStatusWidget"]').count()
        stop_button = page.locator('[data-testid="stChatInput"] button[aria-label="Stop"]').count()
        assistant_messages = page.locator('[data-testid="stChatMessage"]').count()
        if assistant_messages >= 2 and running == 0 and stop_button == 0:
            page.wait_for_timeout(1500)
            return True
    return False


def main() -> int:
    results: list[tuple[str, str]] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        page = context.new_page()

        wait_app(page)
        print("app ready", flush=True)

        # Screenshot every page (desktop)
        for label, slug in PAGES:
            click_nav(page, label)
            path = OUT / f"{slug}-desktop.png"
            page.screenshot(path=str(path), full_page=False)
            results.append((label, str(path)))
            print(f"captured {label} -> {path.name}", flush=True)

        # Research Assistant: live English question (streaming + sources)
        click_nav(page, "Research Assistant")
        ok_en = send_chat(page, "What are shape memory polymers used for in additive manufacturing?")
        page.screenshot(path=str(OUT / "08-assistant-english-answer-desktop.png"), full_page=False)
        results.append(("English answer", str(OUT / "08-assistant-english-answer-desktop.png")))
        print("english answer captured:", ok_en, flush=True)

        # Scroll down to show sources panel, then screenshot
        page.mouse.wheel(0, 4000)
        page.wait_for_timeout(1200)
        page.screenshot(path=str(OUT / "09-assistant-english-sources-desktop.png"))
        results.append(("English sources", str(OUT / "09-assistant-english-sources-desktop.png")))

        # Arabic question (RTL rendering)
        page.mouse.wheel(0, 6000)
        ok_ar = send_chat(page, "ما هي استخدامات البوليمرات ذاكرة الشكل في التصنيع الإضافي؟")
        page.wait_for_timeout(1000)
        page.mouse.wheel(0, 8000)
        page.wait_for_timeout(1200)
        page.screenshot(path=str(OUT / "10-assistant-arabic-answer-desktop.png"))
        results.append(("Arabic answer", str(OUT / "10-assistant-arabic-answer-desktop.png")))
        print("arabic answer captured:", ok_ar, flush=True)

        # Tablet viewport
        page.set_viewport_size({"width": 834, "height": 1112})
        page.wait_for_timeout(1500)
        page.screenshot(path=str(OUT / "11-assistant-tablet.png"))
        results.append(("Tablet assistant", str(OUT / "11-assistant-tablet.png")))

        # Settings at tablet width
        click_nav(page, "Settings")
        page.wait_for_timeout(1500)
        page.screenshot(path=str(OUT / "12-settings-tablet.png"))
        results.append(("Tablet settings", str(OUT / "12-settings-tablet.png")))

        context.close()
        browser.close()

    print()
    for label, path in results:
        size = Path(path).stat().st_size
        print(f"{label}: {path} ({size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
