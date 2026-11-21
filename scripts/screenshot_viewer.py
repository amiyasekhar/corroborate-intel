"""Screenshot the viewer with Playwright (development-only tool).

Usage: python scripts/screenshot_viewer.py [substring]

With a substring, only the shots whose name contains it are taken (for quick checks);
with none, the folder is cleared and every shot is retaken.

Serves viewer/ on a local port, opens it in headless Chromium and writes PNGs to
viewer/screenshots/. Fails if the page logs a console error or requests anything
from another host (the viewer must work with no network).

Setup, once: pip install playwright && python -m playwright install chromium
"""

from __future__ import annotations

import functools
import http.server
import pathlib
import sys
import threading

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[1]
VIEWER = ROOT / "viewer"
OUT = VIEWER / "screenshots"

# Both views of both testbeds at 1440 and 1024 wide, then states and small screens.
# Each shot: name, width, height, url hash, what to capture.
#   "viewport"      Research view: the screen as loaded. Analyst view: the screen with
#                   "Explore the queue yourself" brought to the top, with no further scrolling
#   "landing"       Analyst view: the screen as loaded, which is the top of the story
#   "#id"           one panel, scrolled into view and captured whole
#   "open-sheet"    tap the first row that has a path, then capture the viewport
#   "open-glossary" open "What the words mean", then capture the viewport
SHOTS = []
for tb in ("vast2020", "icij"):
    for w, h in ((1440, 900), (1024, 768)):
        SHOTS += [
            (f"{tb}-analyst-{w}", w, h, f"#view=analyst&testbed={tb}", "viewport"),
            (f"{tb}-research-bench-{w}", w, h, f"#view=research&testbed={tb}", "viewport"),
            (f"{tb}-research-convergence-{w}", w, h, f"#view=research&testbed={tb}", "#convergence"),
            (f"{tb}-research-methods-{w}", w, h, f"#view=research&testbed={tb}", "#methods"),
        ]
# The story: the landing screen, then every section on its own, on a phone and on a desktop.
STORY_PHONE_MAX = 900  # a story section on a 390 by 844 phone must be about one screen
for tb in ("vast2020", "icij"):
    for w, h in ((390, 844), (1440, 900)):
        SHOTS.append((f"{tb}-story-landing-{w}", w, h, f"#view=analyst&testbed={tb}", "landing"))
        SHOTS += [(f"{tb}-story-{i}-{w}", w, h, f"#view=analyst&testbed={tb}", f"#story-{i}") for i in range(1, 7)]
        SHOTS.append((f"{tb}-story-bottom-{w}", w, h, f"#view=analyst&testbed={tb}", "#story-bottom"))
SHOTS.append(("vast2020-story-pick-selected-390", 390, 844, "#view=analyst&testbed=vast2020", "pick-9"))
# Both panels above the queue collapsed, at 1440 by 850: at least ten queue rows must be visible.
for tb in ("vast2020", "icij"):
    SHOTS.append((f"{tb}-analyst-collapsed-850", 1440, 850, f"#view=analyst&testbed={tb}&brief=0&trust=0", "viewport"))
SHOTS += [
    ("vast2020-analyst-1920", 1920, 1080, "#view=analyst&testbed=vast2020", "viewport"),
    ("vast2020-analyst-glossary-1440", 1440, 900, "#view=analyst&testbed=vast2020", "open-glossary"),
    ("vast2020-analyst-no-exported-path-1440", 1440, 900, "#view=analyst&testbed=vast2020&node=462290", "viewport"),
    ("icij-analyst-two-link-path-1440", 1440, 900, "#view=analyst&testbed=icij&node={icij_two_hop}", "viewport"),
    ("vast2020-research-other-method-1440", 1440, 900, "#view=research&testbed=vast2020&method=max_direct_edge&scope=person&node=462290", "viewport"),
    ("vast2020-research-all-types-1440", 1440, 900, "#view=research&testbed=vast2020&scope=all", "viewport"),
    ("icij-research-two-hop-path-1440", 1440, 900, "#view=research&testbed=icij&node={icij_two_hop}", "viewport"),
    ("vast2020-analyst-tablet-820", 820, 1180, "#view=analyst&testbed=vast2020", "viewport"),
    ("icij-analyst-tablet-evidence-820", 820, 1180, "#view=analyst&testbed=icij", "open-sheet"),
    ("vast2020-analyst-mobile-390", 390, 844, "#view=analyst&testbed=vast2020", "viewport"),
    ("vast2020-analyst-mobile-queue-390", 390, 844, "#view=analyst&testbed=vast2020", ".queue"),
    ("vast2020-analyst-mobile-evidence-390", 390, 844, "#view=analyst&testbed=vast2020", "open-sheet"),
    ("icij-analyst-mobile-queue-390", 390, 844, "#view=analyst&testbed=icij", ".queue"),
    ("icij-analyst-mobile-evidence-390", 390, 844, "#view=analyst&testbed=icij", "open-sheet"),
    ("vast2020-research-mobile-list-390", 390, 844, "#view=research&testbed=vast2020", "viewport"),
    ("icij-research-mobile-evidence-390", 390, 844, "#view=research&testbed=icij", "open-sheet"),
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
        if len(sys.argv) <= 1:
            for old in OUT.glob("*.png"):
                old.unlink()
        only = sys.argv[1] if len(sys.argv) > 1 else ""
        for name, w, h, frag, action in SHOTS:
            if only and only not in name:
                continue
            frag = frag.replace("{icij_two_hop}", str(two_hop))
            # 2x only for the 1440 Analyst view and bench shots (the ones shown in talks); 1x elsewhere keeps the repo small
            page = browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=2 if name.endswith(("-analyst-1440", "-research-bench-1440")) else 1)
            page.on("console", lambda m, n=name: problems.append(f"{n}: console {m.type}: {m.text}") if m.type == "error" else None)
            page.on("pageerror", lambda e, n=name: problems.append(f"{n}: page error: {e}"))
            page.on("request", lambda r, n=name: problems.append(f"{n}: off-host request {r.url}") if not r.url.startswith(base) else None)
            page.goto(base + frag)
            analyst = "view=analyst" in frag
            row = ".arow" if analyst else ".row"
            page.wait_for_selector(row)
            page.wait_for_selector("#methods-body .method", state="attached")
            path = OUT / f"{name}.png"
            if action == "open-sheet":
                page.click(f"{row}[data-path='1']")
                page.wait_for_timeout(300)
            if action == "open-glossary":
                page.click("#glossary summary")
            if analyst:
                page.wait_for_selector("#story-6")
            if analyst and action == "viewport":
                page.evaluate("document.getElementById('explore').scrollIntoView({block: 'start'})")
            if action.startswith("pick-"):
                # select a pick in the map: the queue below must follow, and the page must not jump
                before = page.evaluate("window.scrollY")
                page.locator("#story-4").scroll_into_view_if_needed()
                page.locator(f"#story-map .m-pick >> nth={int(action[5:]) - 1}").click()
                page.wait_for_timeout(150)
                got = page.evaluate("""() => ({ sel: document.querySelector('.arow[aria-selected="true"]')?.getAttribute('aria-label') || '',
                    picked: document.querySelector('#story-4 .story-picked').textContent, sheet: document.body.classList.contains('sheet-open') })""")
                if not got["sel"].startswith(f"Position {action[5:]}.") or f"pick {action[5:]}" not in got["picked"] or got["sheet"]:
                    problems.append(f"{name}: selecting a pick in the map did not select it in the queue ({got})")
            page.wait_for_timeout(150)
            if action[0] in "#.":
                loc = page.locator(action)
                loc.scroll_into_view_if_needed()
                page.wait_for_timeout(150)
                loc.screenshot(path=str(path))
                if action.startswith("#story-"):
                    box = loc.bounding_box()
                    hw = page.evaluate("""(sel) => { const h = document.querySelector(sel + ' .step__headline'); return h ? h.textContent.trim().split(/\\s+/).length : 0; }""", action)
                    bottom = action == "#story-bottom"  # the bottom line has a kicker and two sentences, no headline
                    print(f"  {name}: {round(box['height'])}px tall" + ("" if bottom else f", headline {hw} words"))
                    if action == "#story-4":
                        lab = page.evaluate("""() => { const t = [...document.querySelectorAll('#story-map .m-n')].filter((e) => getComputedStyle(e).display !== 'none').map((e) => e.getBoundingClientRect());
                          let over = 0; for (let i = 0; i < t.length; i += 1) for (let j = i + 1; j < t.length; j += 1) if (t[i].left < t[j].right && t[i].right > t[j].left && t[i].top < t[j].bottom && t[i].bottom > t[j].top) over += 1;
                          return { shown: t.length, hidden: document.querySelectorAll('#story-map .m-n.is-hidden').length, over }; }""")
                        print(f"  {name}: {lab['shown']} pick numbers shown, {lab['hidden']} hidden until selected, {lab['over']} overlapping pairs")
                        if lab["over"]:
                            problems.append(f"{name}: {lab['over']} pairs of pick numbers overlap in the map")
                    if bottom:
                        n = page.locator("#story-bottom .step__support").count()
                        if n != 2 or page.locator("#story-bottom svg, #story-bottom .step__num").count():
                            problems.append(f"{name}: the bottom line must be two sentences with no badge and no graphic")
                    elif hw == 0 or hw > 14:
                        problems.append(f"{name}: headline has {hw} words")
                    if w == 390 and box["height"] > STORY_PHONE_MAX:
                        problems.append(f"{name}: section is {round(box['height'])}px tall on a phone, more than about one screen")
                    small = page.evaluate("""(sel) => [...document.querySelectorAll(sel + ' svg text')].filter((t) => parseFloat(getComputedStyle(t).fontSize) < 10).length""", action)
                    if small:
                        problems.append(f"{name}: {small} labels in the graphic are under 10px")
            else:
                page.screenshot(path=str(path))
            if "-story-landing-" in name:
                top = page.evaluate("""() => { const r = document.querySelector('#story-1 .step__headline').getBoundingClientRect(); return r.top >= 0 && r.bottom <= window.innerHeight; }""")
                if not top or page.evaluate("window.scrollY") != 0:
                    problems.append(f"{name}: the first story headline is not on the landing screen")
            if name.endswith("-analyst-1440"):
                # Acceptance test (viewer/DESIGN_SYSTEM.md, Analyst view): everything a first-time reader
                # needs to answer the five questions is on screen at 1440 wide with no scrolling.
                missing = page.evaluate("""() => {
                  const need = {
                    'what this is (line under the heading)': ['#explore-lede'],
                    'what this is and what it started from (orientation)': [...document.querySelectorAll('#brief-list li')],
                    'how far to trust it': [...document.querySelectorAll('#trust-list li')],
                    'what the list is': ['#queue-title', '#queue-lede', '#queue-meta'],
                    'why this entry (queue row)': ['.arow[aria-selected="true"] .arow__why'],
                    'why this entry (evidence sentence)': ['#a-evidence-body .lead'],
                  };
                  const bad = [];
                  for (const [what, els] of Object.entries(need)) {
                    if (!els.length) bad.push(what + ': nothing rendered');
                    for (const e of els) {
                      const el = typeof e === 'string' ? document.querySelector(e) : e;
                      if (!el || !el.textContent.trim()) { bad.push(what + ': empty'); continue; }
                      const r = el.getBoundingClientRect();
                      if (r.bottom > window.innerHeight || r.top < 0 || r.width === 0) bad.push(what + ': not fully on screen');
                    }
                  }
                  const n = { orientation: document.querySelectorAll('#brief-list li').length, trust: document.querySelectorAll('#trust-list li').length };
                  if (n.orientation !== 3) bad.push('orientation has ' + n.orientation + ' statements, not 3');
                  if (n.trust < 4) bad.push('trust panel has only ' + n.trust + ' statements');
                  return bad;
                }""")
                problems += [f"{name}: acceptance: {m}" for m in missing]
                # the Analyst view shows no method name, score or weight
                text = page.locator("#analyst-view").inner_text().lower()
                # "score" and "scores" as words; "scored highest" is a plain verb and is allowed
                import re
                for word in ("lbp", "belief", "weight", r"\bscores?\b", "max_direct_edge", "two_hop"):
                    if re.search(word, text):
                        problems.append(f"{name}: Analyst view shows the word '{word}'")
            if "-analyst-collapsed-" in name:
                got = page.evaluate("""() => {
                  const list = document.querySelector('#alist').getBoundingClientRect();
                  const rows = [...document.querySelectorAll('.arow')].filter((r) => {
                    const b = r.getBoundingClientRect();
                    return b.top >= list.top - 0.5 && b.bottom <= Math.min(list.bottom, window.innerHeight) + 0.5;
                  }).length;
                  const h = (id) => Math.round(document.getElementById(id).getBoundingClientRect().height);
                  const one = (id) => { const e = document.getElementById(id); return e.scrollHeight <= e.clientHeight + 1 && e.getBoundingClientRect().height < 24; };
                  return { rows, brief: h('brief'), trust: h('trust'), briefOne: one('brief-summary'), trustOne: one('trust-summary'), hash: location.hash,
                           cut: [...document.querySelectorAll('.arow__status')].filter((s) => s.scrollWidth > s.clientWidth + 1).length };
                }""")
                print(f"  {name}: {got['rows']} full queue rows visible; collapsed panels {got['brief']}px and {got['trust']}px tall; {got['cut']} status labels cut off")
                if got["rows"] < 10:
                    problems.append(f"{name}: only {got['rows']} queue rows are fully visible; at least 10 are required")
                if not (got["briefOne"] and got["trustOne"]) or max(got["brief"], got["trust"]) > 56:
                    problems.append(f"{name}: a collapsed panel is not one line ({got['brief']}px, {got['trust']}px)")
                if "brief=0" not in got["hash"] or "trust=0" not in got["hash"]:
                    problems.append(f"{name}: the collapsed state is not kept in the URL hash ({got['hash']})")
                if got["cut"]:
                    problems.append(f"{name}: {got['cut']} status labels do not fit on one line")
            if name.endswith("-analyst-1440"):
                cut = page.evaluate("[...document.querySelectorAll('.arow__status')].filter((s) => s.scrollWidth > s.clientWidth + 1).length")
                if cut:
                    problems.append(f"{name}: {cut} status labels do not fit on one line at 1440")
                if "brief=0" in page.evaluate("location.hash") or page.locator(".fold.is-collapsed").count():
                    problems.append(f"{name}: the panels are not expanded by default")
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
