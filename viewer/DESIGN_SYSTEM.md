# corroborate-intel viewer: design system

Practical spec for the static evidence viewer. Read this before adding a panel. The repo rules in `CLAUDE.md` (privacy rule, language rule) bind every string in this folder; `scripts/lint_viewer.py` and `scripts/validate_viewer.py` enforce them.

## 1. Product

A read-only bench for inspecting one precomputed ranking experiment at a time. It renders `data/<testbed>.json`, a copy of the committed `results/<testbed>/E1/viewer.json`. Nothing is computed beyond sorting and ranking the exported scores.

Users and their one task each:

| User | Setting | Task |
|---|---|---|
| Author | 10-minute talk, projector, 1440 to 1920 wide | Pick a ranked node, show its evidence path, compare methods |
| Grader | Laptop, with the report open | Check that a number or path in the report is real |
| Portfolio reader | Any device, including a phone | Understand in a minute what was ranked and how honestly it is reported |

Assumptions made, to revisit at review:

- The viewer shows one draw per testbed, the one in the export. It never reports AP or any cross-draw metric; those live in the report.
- "Candidates" means non-seed nodes. On VAST the default scope is persons, the paper's primary metric (decision D1), so rank 1 in the viewer is the paper's top-ranked person.
- A tied score is shown as the range of ranks it spans (for example `2–3`, or `1–1,930` for a baseline that gives most persons the same value) and is drawn at the middle of that range on the rank strip. The paper breaks ties with a seeded permutation that the export does not carry; the middle of the range is the expected rank under it. Giving ties the smallest rank was tried first and rejected: it drew a heavily tied baseline at rank 1 on every row.

## 2. Limits of the export that the UI states in place

These are facts of the data. The UI says them where they apply. It does not work around them.

1. **Paths exist for 10 nodes per file** (the top 10 candidates under the file's method). Rows with a path carry a path mark. Any other selection shows the "no path exported" state, never a blank panel.
2. **The VAST list is partial**: the top 2,000 nodes under `lbp_norm` plus every seed and held-out positive, 2,013 of 15,000. Under the file's method, ranks are exact down to the cut and shown as `>N` beyond it. The cut is found from the file: the longest prefix in descending score order, ended at its last unlabelled row, so a labelled row appended after the cut is never counted as inside it. Under any other method, ranks are positions within the exported rows, and a notice above the list says so. The ICIJ export is the whole working graph, so its ranks are exact.
3. **`path_subgraph.edges` covers only the path nodes.** "Other links" is captioned as links among exported path nodes, not a neighbourhood.

## 3. Direction

**Paper and ink: a research instrument.** The reference points are a lab notebook and a well-set statistical table, not a SaaS dashboard. Warm off-white ground, near-black ink, hairline rules, one teal accent, numerals in a monospace face. Density is high where the user compares (the list) and low where the user reads (the evidence path).

Considered and rejected: a dark "intelligence console" look (reads as a claim about the subject matter, and the language rule forbids that tone); a card dashboard with KPI tiles (the viewer has no KPIs by design); default component-library styling (no identity, and the stack forbids the libraries).

Rules that follow from the direction:

- Structure comes from rules and alignment, not from boxes. No cards inside cards. No shadows, except on the mobile detail sheet.
- Radius is 2px everywhere. Borders are 1px.
- Colour carries status and selection only. Everything else is ink on paper.
- Status is never colour alone: seed is a filled square, a held-out positive a filled circle, an unlabelled node a hollow circle.
- No icon library. The four glyphs in use (status marks, path mark) are drawn in CSS or SVG.
- Motion is limited to a 120ms background change on rows and the 180ms slide of the mobile sheet. `prefers-reduced-motion` removes both.

## 4. Tokens (`css/tokens.css`)

**Colour**

| Token | Value | Use |
|---|---|---|
| `--paper` | `#f5f2ea` | Page ground |
| `--surface` | `#fdfcf8` | Panels |
| `--ink` | `#1b1e22` | Text, glyphs |
| `--ink-2` | `#4b5058` | Secondary text |
| `--ink-3` | `#6f737b` | Tertiary text, axis labels |
| `--rule` | `#ddd8cb` | Hairlines |
| `--rule-strong` | `#bdb7a8` | Panel borders, table head rule |
| `--accent` | `#0f5e63` | Selection, selected method, focus ring, seed |
| `--accent-tint` | `#e3eeec` | Selected row ground |
| `--held` | `#a84a16` | Held-out positive (VAST) and listed, held out (ICIJ) |
| `--neutral` | `#8a8e95` | Glyph outline for unlabelled and not on list (never text) |
| `--notice-ink` on `--notice-ground` | `#6b4e0e` on `#f6ecd2` | Notices about limits of the data |
| `--hover` | `#f0ede4` | Row and control hover |

Contrast, computed (WCAG 2 ratio) on `--surface`: ink 16.3, ink-2 7.9, ink-3 4.6, accent 7.3, held 5.6; held on the selected-row tint 4.8; notice text 6.6. All text passes AA. `--neutral` is 3.2 and is used for the glyph outline only, which needs 3.

**Type.** No webfonts: the stack forbids runtime requests, and system faces keep the page instant.

- `--font-serif`: Iowan Old Style, Palatino Linotype, Palatino, Georgia. Wordmark, panel titles, prose.
- `--font-sans`: system-ui stack. Controls, labels.
- `--font-mono`: ui-monospace, SF Mono, Menlo, Consolas, with `tabular-nums`. Every id, rank, score and weight.

Scale in px: 11 (axis), 12 (labels, uppercase with 0.06em tracking), 13 (table body, controls), 15 (prose), 18 (panel title), 24 (selected node). Line height 1.45 for prose, 1.2 for titles.

**Space.** 4px base: 4, 8, 12, 16, 24, 32. Panel padding 16 desktop, 12 mobile. Page gutter 24 desktop, 12 mobile.

**Sizes.** Row height 34, or 58 on phones (two lines). Controls are 30 high with a pointer and 40 below 1024 wide. Header 56.

## 5. Layout

One page. Top to bottom: header, bench, then full-width sections.

- **Header**: wordmark, testbed selector (segmented control), then one line of context for the loaded file (testbed, draw, seeds, working-graph size). Under it, one standing sentence: scores are ranking scores, and a connection is a reason to review a record.
- **Bench** (the screen built first): ranked list on the left, evidence for the selected node on the right. Both scroll inside a bench that fills the viewport.
- **Sections below the bench** (not built yet): convergence, then methods and caveats, each full width with the bench's panel title style.

Breakpoints:

| Width | Behaviour |
|---|---|
| 1280 and up | Bench is two columns, `minmax(0, 1.2fr) minmax(440px, 1fr)`, filling the viewport under the header. Content maxes out at 1760. |
| 1024 to 1279 | Two columns, list `1fr`, evidence `380px`. The rank strip narrows to 112px, tables in the evidence panel fold status under the node, and the path diagram is vertical. |
| 640 to 1023 | One column. The list keeps its full single-line rows. Selecting a row opens the evidence panel as a full-height sheet with a "Ranked list" back control (Escape also closes it). Controls grow to touch size. |
| under 640 | As above, and rows become two lines: rank, then node and score over status and strip. The list header is dropped and a row with a path says so in text. |

Two columns at 820 wide were tried and rejected after a screenshot: the list header overran the evidence panel. Below 1024 the page scrolls past the header and the list panel then fills the screen and scrolls inside it.

Switching testbed replaces every panel. No element shows values from two testbeds at once.

## 6. Components

**Segmented control** (testbed, scope). Buttons in one bordered group; the pressed one is ink on paper inverted. `aria-pressed`.

**Select and search** (method, status filter, node id). Native elements, restyled borders only. Methods are grouped: LBP variants, baselines.

**Ranked list.** A virtualised listbox: only the rows in view exist in the DOM, so 2,000 rows scroll at frame rate. Columns: rank, node (id in mono, type after it, name only if the file has one), status (glyph and label), corroboration score under the selected method, rank strip, path mark. Arrow keys, Home, End and Page keys move the selection.

**Rank strip.** The compact view of a node's rank under every method. A log-scale track from rank 1 (left) to the number of candidates (right). One mark per method: LBP variants are small ink ticks, baselines hollow dots, the selected method a taller accent tick. Marks bunched at the left mean the methods agree the node ranks high. Exact values are in the detail panel's method table; the strip has a text alternative in `title` and `aria-label`.

**Evidence path.** A fixed layered layout, seed at the left and the selected node at the right, drawn in SVG with D3. Chosen over a force layout because a path is ordered and a force layout would place a two-node path differently on every load. Each node: status glyph, id line, status label, belief. Each edge: counts by channel or relationship type above the line, records and weight below. Two nodes get the full width with the edge label centred; five nodes share it evenly and edge labels stack one type per line. Under 520px of panel width the layout turns vertical. Each node carries its role in the path (nearest seed, via, selected node) above its id.

**Method table.** In the detail panel: every method with this node's score and rank, the selected method marked.

**Notice.** One line, `--notice` colours, left rule. Only for limits of the data (section 2).

**States.** Loading: the panel titles render, with "Loading the VAST 2020 export". Error: what failed and the command that fixes it (`python scripts/sync_viewer_data.py`). Empty filter: "No rows match", with a control to clear the filter. No path: the sentence from section 2 item 1, with the method table still shown.

## 7. Wording

- Scores are "corroboration scores". Nodes are "connected to" a seed or "ranked for review".
- Status labels, VAST: "seed", "held-out positive", "unlabelled". ICIJ: "seed, on sanctions list", "on sanctions list, held out", "not on list". The file stores the VAST forms for both; `js/labels.js` maps them.
- An ICIJ node is shown by name only when the file carries one. Otherwise it is its node type and id.
- The lint script holds the list of words that may not appear anywhere in this folder. This document does not repeat them.

## 8. Files

```
index.html
css/tokens.css  css/app.css
js/main.js      state, wiring, URL hash
js/model.js     load, scope, ranks
js/list.js      virtualised ranked list, rank strip
js/evidence.js  detail panel, path diagram
js/format.js    number and id formatting
js/labels.js    testbed, status, method and type labels
vendor/         D3 7.9.0, loaded as a plain script
data/           written by scripts/sync_viewer_data.py; do not edit
content/        methods.json (not written yet)
screenshots/    written by scripts/screenshot_viewer.py
```

Run: `python -m http.server` in this folder. No build step.

## 9. Status

Built: tokens, header, ranked list, evidence panel, on the VAST file. Checked in rendered screenshots at 1920, 1440, 1100, 820 and 390 wide (`scripts/screenshot_viewer.py`, which also fails on a console error, a request to another host, or sideways page scroll). Not built: convergence panel, methods and caveats panel and its `content/methods.json`, the ICIJ view (the selector shows it as not yet available).
