"""Recapture the Arabic answer and sources by scrolling the target element into view."""

from __future__ import annotations

import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(r"C:\Users\abdul\EVIDENCE-AI")
OUT = ROOT / "screenshots" / "runtime-stabilization"
BASE = "http://localhost:8600"


def send_chat(page, text: str) -> None:
    chat = page.locator('[data-testid="stChatInput"] textarea').first
    chat.click()
    chat.fill(text)
    chat.press("Enter")


def wait_done(page, timeout_s: int = 240) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        page.wait_for_timeout(3000)
        running = page.locator('[data-testid="stStatusWidget"]').count()
        messages = page.locator('[data-testid="stChatMessage"]').count()
        if messages >= 2 and running == 0:
            page.wait_for_timeout(1500)
            return True
    return False


def focus_last_message(page) -> None:
    page.locator('[data-testid="stChatMessage"]').last.scroll_into_view_if_needed()
    page.wait_for_timeout(1200)


def main() -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()
        page.goto(BASE, wait_until="domcontentloaded", timeout=30000)
        page.wait_for_selector('[data-testid="stSidebar"]', timeout=20000)
        page.wait_for_timeout(2500)
        page.locator('[data-testid="stSidebar"] button:has-text("Research Assistant")').first.click()
        page.wait_for_timeout(2500)

        # Arabic question first so the Arabic answer is easy to frame
        send_chat(page, "ما هي استخدامات البوليمرات ذاكرة الشكل في التصنيع الإضافي؟")
        done = wait_done(page)
        print("arabic done:", done, flush=True)
        focus_last_message(page)
        page.screenshot(path=str(OUT / "16-assistant-arabic-answer-bottom.png"))

        # Expand the sources panel of the Arabic answer
        try:
            page.locator('summary:has-text("Sources")').last.click()
            page.wait_for_timeout(1500)
            page.locator('summary:has-text("Sources")').last.scroll_into_view_if_needed()
            page.wait_for_timeout(1200)
            page.screenshot(path=str(OUT / "17-assistant-arabic-sources.png"))
            print("arabic sources captured", flush=True)
        except Exception as exc:  # noqa: BLE001
            print("sources expand failed:", exc)

        # English follow-up to prove per-message direction switching
        send_chat(page, "Summarize the key evidence in two sentences.")
        done_en = wait_done(page)
        print("english follow-up done:", done_en, flush=True)
        focus_last_message(page)
        page.screenshot(path=str(OUT / "18-assistant-mixed-conversation.png"))

        # Tablet viewport
        page.set_viewport_size({"width": 834, "height": 1112})
        page.wait_for_timeout(1500)
        focus_last_message(page)
        page.screenshot(path=str(OUT / "19-assistant-tablet-conversation.png"))

        context.close()
        browser.close()

    for name in (
        "16-assistant-arabic-answer-bottom.png",
        "17-assistant-arabic-sources.png",
        "18-assistant-mixed-conversation.png",
        "19-assistant-tablet-conversation.png",
    ):
        path = OUT / name
        print(f"{name}: {path.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
