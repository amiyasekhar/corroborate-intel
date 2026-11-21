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

# Every panel on both testbeds at 1440 and 1024 wide, then states and small screens.
# Each shot: name, width, height, url hash, what to capture.
#   "viewport"      the screen as loaded (the bench)
#   "#id"           one panel, scrolled into view and captured whole
#   "open-sheet"    tap the first row that has a path, then capture the viewport
SHOTS = []
for tb in ("vast2020", "icij"):
    for w, h in ((1440, 900), (1024, 768)):
        SHOTS += [
            (f"{tb}-bench-{w}", w, h, f"#testbed={tb}", "viewport"),
            (f"{tb}-convergence-{w}", w, h, f"#testbed={tb}", "#convergence"),
            (f"{tb}-methods-{w}", w, h, f"#testbed={tb}", "#methods"),
        ]
SHOTS += [
    ("vast2020-bench-1920", 1920, 1080, "#testbed=vast2020", "viewport"),
    ("vast2020-nopath-other-method-1440", 1440, 900, "#testbed=vast2020&method=max_direct_edge&scope=person&node=462290", "viewport"),
    ("vast2020-all-types-1440", 1440, 900, "#testbed=vast2020&scope=all", "viewport"),
    ("icij-two-hop-path-1440", 1440, 900, "#testbed=icij&node={icij_two_hop}", "viewport"),
    ("icij-seeds-1440", 1440, 900, "#testbed=icij&show=seed", "viewport"),
    ("vast2020-tablet-820", 820, 1180, "#testbed=vast2020", "viewport"),
    ("icij-tablet-evidence-820", 820, 1180, "#testbed=icij", "open-sheet"),
    ("vast2020-mobile-list-390", 390, 844, "#testbed=vast2020", "viewport"),
    ("vast2020-mobile-evidence-390", 390, 844, "#testbed=vast2020", "open-sheet"),
    ("icij-mobile-list-390", 390, 844, "#testbed=icij", "viewport"),
    ("icij-mobile-evidence-390", 390, 844, "#testbed=icij", "open-sheet"),
    ("icij-mobile-methods-390", 390, 844, "#testbed=icij", "#methods"),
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
        import json
        icij = json.loads((VIEWER / "data" / "icij.json").read_text())
        two_hop = next((p["target"] for p in icij["path_subgraph"]["paths"] if len(p["path"]) >= 3), icij["path_subgraph"]["paths"][0]["target"])
        for old in OUT.glob("*.png"):
            old.unlink()
        for name, w, h, frag, action in SHOTS:
            frag = frag.replace("{icij_two_hop}", str(two_hop))
            # 2x only for the two 1440 bench shots (the ones shown in talks); 1x elsewhere keeps the repo small
            page = browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=2 if name.endswith("-bench-1440") else 1)
            page.on("console", lambda m, n=name: problems.append(f"{n}: console {m.type}: {m.text}") if m.type == "error" else None)
            page.on("pageerror", lambda e, n=name: problems.append(f"{n}: page error: {e}"))
            page.on("request", lambda r, n=name: problems.append(f"{n}: off-host request {r.url}") if not r.url.startswith(base) else None)
            page.goto(base + frag)
            page.wait_for_selector(".row")
            page.wait_for_selector("#methods-body .method")
            path = OUT / f"{name}.png"
            if action == "open-sheet":
                page.click(".row[data-path='1']")
                page.wait_for_timeout(300)
            page.wait_for_timeout(150)
            if action.startswith("#"):
                loc = page.locator(action)
                loc.scroll_into_view_if_needed()
                page.wait_for_timeout(150)
                loc.screenshot(path=str(path))
            else:
                page.screenshot(path=str(path))
            overflow = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
            if overflow > 0:
                problems.append(f"{name}: page scrolls sideways by {overflow}px")
            # the two testbeds are never on screen together
            other = "ICIJ" if "vast2020" in frag else "VAST"
            if page.locator("#context").inner_text().find(other) >= 0:
                problems.append(f"{name}: context line names the other testbed")
            print(f"wrote {path.relative_to(ROOT)} ({w}x{h})")
            page.close()
        browser.close()
    server.shutdown()
    for p in problems:
        print("FAIL " + p)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
