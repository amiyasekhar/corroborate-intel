"""Screenshot the viewer with Playwright (development-only tool).

Usage: python scripts/screenshot_viewer.py

Serves viewer/ on a local port, opens it in headless Chromium and writes PNGs to
viewer/screenshots/. Fails if the page logs a console error or requests anything
from another host (the viewer must work with no network).

Setup, once: pip install playwright && python -m playwright install chromium
"""

from __future__ import annotations

import functools
import http.server
import pathlib
import threading

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[1]
VIEWER = ROOT / "viewer"
OUT = VIEWER / "screenshots"

# name, width, height, url hash, action before the shot ("" or "open-sheet")
SHOTS = [
    ("vast2020-bench-1440", 1440, 900, "", ""),
    ("vast2020-bench-1920", 1920, 1080, "", ""),
    ("vast2020-nopath-1440", 1440, 900, "#testbed=vast2020&method=max_direct_edge&scope=person&node=462290", ""),
    ("vast2020-narrow-1100", 1100, 800, "", ""),
    ("vast2020-tablet-820", 820, 1180, "", ""),
    ("vast2020-tablet-evidence-820", 820, 1180, "", "open-sheet"),
    ("vast2020-mobile-list-390", 390, 844, "", ""),
    ("vast2020-mobile-evidence-390", 390, 844, "", "open-sheet"),
]


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    handler = functools.partial(Quiet, directory=str(VIEWER))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}/"
    problems: list[str] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for name, w, h, frag, action in SHOTS:
            page = browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=2)
            page.on("console", lambda m, n=name: problems.append(f"{n}: console {m.type}: {m.text}") if m.type == "error" else None)
            page.on("pageerror", lambda e, n=name: problems.append(f"{n}: page error: {e}"))
            page.on("request", lambda r, n=name: problems.append(f"{n}: off-host request {r.url}") if not r.url.startswith(base) else None)
            page.goto(base + frag)
            page.wait_for_selector(".row")
            if action == "open-sheet":
                page.click(".row[data-path='1']")
                page.wait_for_timeout(300)
            page.wait_for_timeout(150)
            path = OUT / f"{name}.png"
            page.screenshot(path=str(path))
            overflow = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
            if overflow > 0:
                problems.append(f"{name}: page scrolls sideways by {overflow}px")
            print(f"wrote {path.relative_to(ROOT)} ({w}x{h})")
            page.close()
        browser.close()
    server.shutdown()
    for p in problems:
        print("FAIL " + p)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
