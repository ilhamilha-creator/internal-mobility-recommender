"""Capture app screenshots for the report — one per view, full-page."""
from playwright.sync_api import sync_playwright
from pathlib import Path

OUT = Path("report/out/screens")
OUT.mkdir(parents=True, exist_ok=True)
BASE = "http://localhost:5173"

TABS = [
    ("Collaborateur", "01_collaborator.png"),
    ("RH / Manager", "02_manager.png"),
    ("Assistant", "03_assistant.png"),
    ("Labo ML", "04_lab.png"),
]

def shot(page, name: str, fname: str, full: bool = True) -> None:
    page.screenshot(path=str(OUT / fname), full_page=full)
    print(f"[shot] {fname}")

def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1600, "height": 1000},
                                device_scale_factor=1.5)
        page.goto(BASE, wait_until="networkidle", timeout=30000)
        page.wait_for_timeout(3000)  # let reco data load

        for label, fname in TABS:
            page.click(f"button:has-text('{label}')")
            page.wait_for_timeout(2500 if label == "Labo ML" else 1500)
            if label == "Assistant":
                # seed a real conversation so the shot shows grounded answers
                inp = page.locator("input[placeholder], textarea").last
                inp.fill("pourquoi PRJ-0005 pour USR-0005 ?")
                page.keyboard.press("Enter")
                page.wait_for_timeout(6000)  # LLM round-trip
                inp.fill("simule USR-0007 sur PRJ-0003")
                page.keyboard.press("Enter")
                page.wait_for_timeout(6000)
            shot(page, label, fname)

        # project detail fiche
        page.goto(f"{BASE}/#/p/PRJ-0005", wait_until="networkidle")
        page.wait_for_timeout(2500)
        shot(page, "project", "05_project.png")

        browser.close()

if __name__ == "__main__":
    main()
