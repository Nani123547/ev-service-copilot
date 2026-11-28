"""Optional real-model browser test. Requires .[browser] and installed Microsoft Edge."""
import os
import socket
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import httpx
import uvicorn
from playwright.sync_api import expect, sync_playwright

from evcopilot.config import ROOT


def main():
    # Test retrieval-only mode without reading, revealing or using any real credential.
    os.environ.pop("GROQ_API_KEY", None)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(
        "evcopilot.api:app", host="127.0.0.1", port=port, log_level="warning",
    ))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                if httpx.get(f"{base}/api/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError("App did not become ready")
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1100})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(base)
            expect(page.get_by_role("heading", name="Less searching.")).to_be_visible()
            page.get_by_role("button", name="Why do EVs need less maintenance?").click()
            page.get_by_role("button", name="Find evidence").click()
            expect(page.locator("#mode")).to_have_text("RETRIEVAL ONLY", timeout=30000)
            page.locator("details").first.locator("summary").click()
            expect(page.locator("details").first.locator("blockquote")).to_be_visible()
            expect(page.locator("details").first.locator("summary")).to_contain_text("PDF p. 8")
            response = page.request.get(f"{base}/api/documents/doe-consumers")
            assert response.status == 200 and response.body().startswith(b"%PDF")
            screenshots = ROOT / "_local" / "screenshots"
            screenshots.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(screenshots / "desktop.png"), full_page=True)
            page.get_by_role("button", name="A model-specific repair question").click()
            page.get_by_role("button", name="Find evidence").click()
            expect(page.locator("#mode")).to_have_text("NOT FOUND", timeout=30000)
            expect(page.locator(".warning")).to_contain_text("certified technician")
            assert page.locator("details").count() == 0
            page.screenshot(path=str(screenshots / "fallback.png"), full_page=True)
            page.set_viewport_size({"width": 390, "height": 844})
            page.screenshot(path=str(screenshots / "mobile.png"), full_page=True)
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            assert not errors, errors
            browser.close()
        print("Browser smoke passed: real retrieval, PDF p. 8, source expansion, "
              "safe fallback, mobile layout, and no JavaScript errors.")
    finally:
        server.should_exit = True
        thread.join(timeout=10)


if __name__ == "__main__":
    main()
