"""Extra screenshot: chat equity answer showing Morocco cities."""
from playwright.sync_api import sync_playwright
from pathlib import Path

OUT = Path("report/out/screens")
BASE = "http://localhost:5173"

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1600, "height": 1000},
                            device_scale_factor=1.5)
    page.goto(BASE, wait_until="networkidle", timeout=30000)
    page.wait_for_timeout(3000)
    page.click("button:has-text('Assistant')")
    page.wait_for_timeout(1200)
    inp = page.locator("input[placeholder], textarea").last
    inp.fill("equite par site")
    page.keyboard.press("Enter")
    page.wait_for_timeout(8000)
    inp.fill("projets pour USR-0005")
    page.keyboard.press("Enter")
    page.wait_for_timeout(6000)
    page.screenshot(path=str(OUT / "06_chat_maroc.png"), full_page=False)
    print("[shot] 06_chat_maroc.png")
    browser.close()
