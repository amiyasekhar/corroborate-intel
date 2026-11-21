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
- "Candidates" means the non-seed nodes of the whole working graph, never the exported rows. The pool size comes from the file's `n_candidates` and is the denominator everywhere: "1,961 of 14,948 candidate persons exported", "Rank 1 of 14,948 candidate persons". On VAST the default scope is persons, the paper's primary metric (decision D1), so rank 1 in the viewer is the paper's top-ranked person. ICIJ has one scope, all non-seed nodes.
- A tied score is shown as the range of ranks it spans (for example `2–3`, or `1–1,930` for a baseline that gives most persons the same value) and is drawn at the middle of that range on the rank strip. The paper breaks ties with a seeded permutation that the export does not carry; the middle of the range is the expected rank under it. Giving ties the smallest rank was tried first and rejected: it drew a heavily tied baseline at rank 1 on every row.

## 2. Limits of the export that the UI states in place

These are facts of the data. The UI says them where they apply. It does not work around them.

1. **Paths exist for 10 nodes per file** (the top 10 candidates under the file's method). Rows with a path carry a path mark. Any other selection shows the "no path exported" state, never a blank panel.
2. **The VAST list is partial, the ranks are not.** The file lists the top 2,000 nodes under `lbp_norm` plus every seed and held-out positive, 2,013 of 15,000. Every listed row carries its true rank under every method, computed in the experiment over all candidates (`ranks[method][scope] = [lo, hi]`). The viewer never ranks exported rows against each other; the first version did, and under any method other than the file's that gave a position within a sample chosen by `lbp_norm`. What remains true and is said under the toolbar when another method is selected: a node ranked high under that method may be absent from the list. The ICIJ export is the whole working graph.
3. **`path_subgraph.edges` covers only the path nodes.** "Other links" is captioned as links among exported path nodes, not a neighbourhood.
4. **Retention.** Held-out positives outside the working graph cannot be ranked by any method. The line under the toolbar and the caveats text state the count from the file: on VAST how many held-out persons are in the graph and how many the cap removed, on ICIJ how many held-out entities are within the graph.

## 3. Direction

**Paper and ink: a research instrument.** The reference points are a lab notebook and a well-set statistical table, not a SaaS dashboard. Warm off-white ground, near-black ink, hairline rules, one teal accent, numerals in a monospace face. Density is high where the user compares (the list) and low where the user reads (the evidence path).

Considered and rejected: a dark "intelligence console" look (reads as a claim about the subject matter, and the language rule forbids that tone); a card dashboard with KPI tiles (the viewer has no KPIs by design); default component-library styling (no identity, and the stack forbids the libraries).

Rules that follow from the direction:

- Structure comes from rules and alignment, not from boxes. No cards inside cards. No shadows, except on the mobile detail sheet.
- Radius is 2px everywhere. Borders are 1px.
- Colour carries status and selection only. Everything else is ink on paper.
- Status is never colour alone: seed is a filled square, a held-out positive a filled circle, an unlabelled node a hollow circle.
- No icon library. The four glyphs in use (status marks, path mark) are drawn in CSS or SVG.
- Motion is limited to a 120ms background change on rows and the 180ms slide of the mobile sheet. `prefers-reduced-motion` removes both. The story adds none: nothing animates on scroll, the page never scrolls on its own, and the map's layout is computed to rest before it is drawn.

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

One page, two views chosen in the header. Analyst view (the default) is described in sections 9 and 10; it opens on the story, with the queue below. Research view, top to bottom: header, bench, then full-width sections.

- **Header**: wordmark, testbed selector (segmented control), then one line of context for the loaded file (testbed, draw, seeds, working-graph size). Under it, the standing sentence (scores are ranking scores, and a connection is a reason to review a record), one sentence specific to the loaded testbed, and three anchor links to the sections.
- **Bench** (the screen built first): ranked list on the left, evidence for the selected node on the right. Both scroll inside a bench that fills the viewport.
- **Sections below the bench**: convergence, then methods and caveats, each a full-width panel with the bench's panel head.

Breakpoints:

| Width | Behaviour |
|---|---|
| 1280 and up | Bench is two columns, `minmax(0, 1.2fr) minmax(440px, 1fr)`, filling the viewport under the header. Content maxes out at 1760. |
| 1024 to 1279 | Two columns, list `1fr`, evidence `380px`. The rank strip narrows to 112px, tables in the evidence panel fold status under the node, and the path diagram is vertical. |
| 640 to 1023 | One column. The list keeps its full single-line rows. Selecting a row opens the evidence panel as a full-height sheet with a "Ranked list" back control (Escape also closes it). Controls grow to touch size. |
| under 640 | As above, and rows become two lines: rank, then node and score over status and strip. The list header is dropped and the path mark moves under the rank. |

Two columns at 820 wide were tried and rejected after a screenshot: the list header overran the evidence panel. Below 1024 the page scrolls past the header and the list panel then fills the screen and scrolls inside it.

Switching testbed replaces every panel. No element shows values from two testbeds at once.

## 6. Components

**Segmented control** (testbed, scope). Buttons in one bordered group; the pressed one is ink on paper inverted. `aria-pressed`.

**Select and search** (method, status filter, node id). Native elements, restyled borders only. Methods are grouped: LBP variants, baselines.

**Ranked list.** A virtualised listbox: only the rows in view exist in the DOM, so 2,000 rows scroll at frame rate. Columns: rank, node (id in mono, type after it, name only if the file has one), status (glyph and label), corroboration score under the selected method, rank strip, path mark. Arrow keys, Home, End and Page keys move the selection.

**Rank strip.** The compact view of a node's rank under every method. A log-scale track from rank 1 (left) to the number of candidates (right). One mark per method: LBP variants are small ink ticks, baselines hollow dots, the selected method a taller accent tick. Marks bunched at the left mean the methods agree the node ranks high. Exact values are in the detail panel's method table; the strip has a text alternative in `title` and `aria-label`.

**Evidence path.** A fixed layered layout, seed at the left and the selected node at the right, drawn in SVG with D3. Chosen over a force layout because a path is ordered and a force layout would place a two-node path differently on every load. Each node: status glyph, id line, status label, belief. Each edge: counts by channel or relationship type above the line, records and weight below. Two nodes get the full width with the edge label centred; five nodes share it evenly and edge labels stack one type per line. Under 520px of panel width the layout turns vertical. Each node carries its role in the path (nearest seed, via, selected node) above its id.

**Method table.** In the detail panel: every method with this node's score and rank, the selected method marked.

**Retention line.** One quiet line under the toolbar, ink-2 with the counts in ink: held-out positives in the working graph, and how many cannot be ranked. It also carries the "may be absent" sentence of section 2 item 2. The amber notice of the first version is gone with the biased ranks it labelled; its tokens stay for a future limit of the data.

**Convergence.** Small multiples: one chart per LBP run, all on the same axes (sweep on x, residual on a log y), the tolerance as a dashed line in `--held`. Chosen over one chart with eight lines because it needs no legend and no colour coding, and each run keeps its name, sweep count, final residual and whether it converged or was not monotone. The selected method's cell takes the accent tint. Cells sit in a ruled grid, not in separate boxes.

**Methods and caveats.** Two columns: prose on the left (what the paper found on this testbed, then caveats, serif), a definition list of every method on the right, LBP variants then baselines, the selected method tinted. Text comes from `content/methods.json`, one block per testbed plus a shared block; only the loaded testbed's block is rendered. Numbers in that file are the paper's test-draw results in words; the retention sentence is built from the loaded file.

**States.** Loading: the panel titles render, with "Loading the VAST 2020 export". Error: what failed and the command that fixes it (`python scripts/sync_viewer_data.py`). Empty filter: "No rows match", with a control to clear the filter. No path: the sentence from section 2 item 1, with the method table still shown.

## 7. Wording

- Scores are "corroboration scores". Nodes are "connected to" a seed or "ranked for review".
- Status labels, VAST: "seed", "held-out positive", "unlabelled". ICIJ: "seed, on sanctions list", "on sanctions list, held out", "not on list". The file stores the VAST forms for both; `js/labels.js` maps them.
- An ICIJ node is shown by name only when the file carries one. Otherwise it is its node type and id. The viewer never builds a name from anything else.
- The denominator noun follows the scope: "candidate persons", "candidates of any type" (VAST), "candidate nodes" (ICIJ).
- The lint script holds the list of words that may not appear anywhere in this folder. This document does not repeat them.

## 8. Files

```
index.html
css/tokens.css  css/app.css
js/main.js      state, wiring, URL hash
js/model.js     load, true ranks from the file, retention
js/list.js      virtualised ranked list, rank strip
js/evidence.js  detail panel, path diagram
js/panels.js    convergence, methods and caveats
js/analyst.js   Analyst view: orientation, trust, queue rows, evidence in plain words
js/story.js     the six-section story and its graphics (scale, marks, map, centred diagram, bar)
js/storydata.js the story's facts and headlines, computed from the file; no DOM, so Node can run it
js/plain.js     plain-language sentences and counts
js/format.js    number and id formatting
js/labels.js    testbed, status, method and type labels
vendor/         D3 7.9.0, loaded as a plain script
data/           written by scripts/sync_viewer_data.py; do not edit
content/        methods.json: findings, caveats and one paragraph per method (Research view)
                analyst.json: orientation, trust statements with sourced numbers, wording, glossary
                story.json: the six sections' sentence templates, wording and sourced dataset sizes
screenshots/    written by scripts/screenshot_viewer.py
```

Run: `python -m http.server` in this folder. No build step.

## 9. Analyst view

The default view, for a reader who has never seen the paper. It is the same product with a simpler front door: the same tokens, type, panels, glyphs, list and path diagram as the Research view, with plain wording and fewer parts. The Research view (bench, convergence, methods and caveats) is unchanged and one click away in the header; the choice is in the URL hash (`view=analyst` or `view=research`).

The view opens on the story (section 10). Under it, headed "Explore the queue yourself", is everything this section describes. What that part shows, top to bottom: a strip saying this is a tested ranking experiment and not a deployed tool, with the "What the words mean" disclosure (eight entries at most); "What you are looking at", three numbered statements for the loaded testbed; "How far to trust this", five statements; the review queue; and "Why this entry is here".

**Collapsible panels.** "What you are looking at" and "How far to trust this" each fold to one line: the title, a one-line summary and a Show control. Both are expanded on first load, so a first-time reader meets the orientation and the limits before the queue. The state is in the URL hash (`brief=0`, `trust=0`; absent means expanded), so a presenter can open the page with the queue given the room. With both collapsed at 1440 by 850, ten full queue rows are visible on either testbed; the screenshot script fails below ten, or if a collapsed panel is taller than one line.

What it leaves out, on purpose: method names, the method selector, the rank strip, scores, beliefs, weights, path cost and search counts. There is no score bar and no raw score: on ICIJ the top scores are all above 0.99 and on VAST they differ in the fourth decimal, so either would read as certainty. Queue position and two counts are the visible cue, and both the queue and the evidence panel say that position is an order, not a measure of certainty. `scripts/screenshot_viewer.py` fails if the Analyst view shows the words score, weight, belief or a method name.

**Review queue.** Columns: position (the true rank under the file's method; a range when tied), entry with its short status label under it, the "Why it is here" sentence, then two right-aligned numeric columns to scan, how many of the starting set it links to directly and how many records are behind those links. Rows are 46px, two lines (60px from 1024 to 1279, where the sentence takes three). One or two sentences under the title say what the list is and, on ICIJ, what the counts are counted in.

**The sentence and the columns always agree.** `scripts/check_analyst_sentences.mjs` runs `js/plain.js` itself over every queue row of both files and fails if a number in a sentence differs from the row's columns. `scripts/validate_viewer.py` runs it. It exists because the first ICIJ wording counted links ("2 officer links") beside a column counting records (7), which disagreed on 73 rows.

**Why it is here.** Built in `js/plain.js` from the row's `seed_links` in the file: "Direct contact with 5 known members: 91 records by phone and email." A row with no direct link says so and gives the number within two links. On ICIJ the wording is "Directly linked to 2 entities on the sanctions list: 2 officer links", neutral about which record is the officer, because the collapsed edge keeps no direction. When the records behind those links are a different number, the sentence gives both: "2 officer links, 7 records."

**One unit, and where the file has only another.** On ICIJ direct links are counted in entities on the sanctions list. The file carries the two-link count in seed nodes only, and one listed entity can be several nodes, so that count cannot be worded as entities. It is called "list entries" everywhere it appears ("No direct link; within two links of 13 list entries."), the note above the columns says the two counts use different units and why, and the glossary defines a list entry. The earlier wording called them "records on the sanctions list" beside "entities on the sanctions list" with no explanation.

**Evidence panel.** An entry with direct links to the starting set shows all of them at once: one sentence with the totals, then the centred diagram of section 10 (the entry in the middle, one square per known member or listed entity, line thickness and a number for the records), then the same links written out one per line, then "Also linked to". An entry with no direct link keeps the path diagram, with "known member" and "selected person" (ICIJ: "on sanctions list" and "selected record") and counts written out. The single-path line was replaced for linked entries because it showed one link of several and hid the difference between repeated contact with a few members and single contacts with many.

**Status wording.** Full, used in the evidence panel, in each row's accessible name and in the glossary. VAST: "known member (given to the system)", "member hidden from the system as a test", "not in the answer key". ICIJ: "on sanctions list (given to the system)", "on sanctions list, hidden as a test", "not on list". Short, used in the queue so a status fits on one line at 1440: "known member", "hidden member (test)", "not in answer key"; ICIJ "on list, given", "on list, hidden (test)", "not on list". The screenshot script fails if a status label is cut off at 1440.

**Numbers in "How far to trust this".** Two sources, kept apart. From the report: the P@25 of the file's method and of one baseline, stored in `content/analyst.json` with the table each comes from and checked against that table by `scripts/validate_viewer.py`. P@25 is a fraction of the first 25 entries, so the sentence shows P@25 times 25 to one decimal, which keeps the table's three digits. From the file on screen: the number of seeds, and how many held-out positives are in or outside the working graph.

| Sentence | Value | Source |
|---|---|---|
| VAST, hidden members in the first 25 | 12.0 | `tables/vast_e1_test.tex`, lbp_norm, P@25 0.480 |
| VAST, the simple rule | 12.4 | `tables/vast_e1_test.tex`, max_direct_edge, P@25 0.497 |
| VAST, hidden members outside the graph | 43 of 74 | viewer file, `graph.heldout_person_dropped` and `heldout_person_total` |
| ICIJ, hidden listed entities in the first 25 | 2.4 | `tables/icij_e1_test.tex`, lbp_reltype, P@25 0.097 |
| ICIJ, counting within two links | 4.4 | `tables/icij_e1_test.tex`, two_hop_count, P@25 0.177 |
| ICIJ, hidden listed entities reachable | 49 of 146 | viewer file, `graph.retained_in_working_graph` and `n_heldout_entities` |
| Test runs | 7 | the file's `config.test_draws` |

**Layout.** At 1280 and up the view fills the viewport: orientation above the queue, trust above the evidence panel, in the bench's two columns. From 1024 to 1279 the same two columns with a 600px lower row, and the page scrolls. Below 1024 one column: orientation, trust, queue, with the evidence panel as the same full-height sheet the Research view uses. On phones a queue row is position, entry and status, then the sentence; the two numeric columns are dropped because the sentence states both.

**Acceptance test.** A first-time reader at 1440 wide, with "Explore the queue yourself" at the top of the screen and no further scrolling or hovering, can answer five questions. The answers below use only words visible in `screenshots/vast2020-analyst-1440.png` and `screenshots/icij-analyst-1440.png`; the screenshot script also fails if any of these elements is off screen at that size.

1. *What is this?* VAST: "This is a tested ranking experiment, not a deployed tool." (the line under the heading) and "This is a synthetic test dataset: an invented communication network from the VAST 2020 challenge, with a group planted in it. It contains no real people." ICIJ: the same first sentence and "These are real leaked corporate records from the ICIJ Offshore Leaks database: companies, their officers and the intermediaries that set them up."
2. *What did the system start from?* VAST: "The system was given 19 known members of that group, and nothing else about who belongs to it." ICIJ: "The starting set is 146 entities on a sanctions list in the OpenSanctions snapshot of 2026-11-04. A listing is list membership and nothing more."
3. *What is this list?* VAST: "Review queue", "Every other person, in the order the system ranked them: most strongly connected to the known members first. Position 1 is first in line for review." and "Showing 1,961 of the 14,948 people ranked". ICIJ: "Review queue", "The other records, in the order the system ranked them: most strongly connected to the entities on the sanctions list first. Direct links are counted in entities on the list. The two-link count is in list entries, the only unit the file has for it: one entity can appear as several entries." and "1,296 records ranked".
4. *Why is this particular entry on it?* VAST, the selected row: "Direct contact with 5 known members: 91 records by phone and email." and beside it: "Person 649553 has direct contact with 5 known members: 91 records (40 phone calls and 51 emails)." ICIJ: "Directly linked to 2 entities on the sanctions list: 2 officer links." and "Intermediary 80000191 is directly linked to 2 entities on the sanctions list: 2 officer links."
5. *How far should I trust it?* VAST: "In testing, 12.0 of the first 25 entries were hidden members, on average across the 7 test runs.", "A simple rule does about as well: ranking by the strongest single link to a known member finds 12.4 of the first 25.", "On this run 43 of the 74 hidden members were outside the part of the network the system looked at, so they cannot appear in this queue.", "This page shows the test run whose ranking as a whole scored highest, not the one with the most hidden members in the first 25.", "Entries are leads for review, not findings." ICIJ: "In testing, 2.4 of the first 25 entries were hidden listed entities, on average across the 7 test runs.", "A simpler rule ranks better than the model: counting listed entities within two links finds 4.4 of the first 25.", "On this run only 49 of the 146 hidden listed entities were reachable at all. The other 97 cannot appear in this queue.", "This page shows the model's best of the 7 test runs.", "A sanctions listing is list membership and nothing more. Entries are leads for review, not findings."

The check was re-run with both panels expanded after the three fixes of the second review (sentence and columns, one unit, row density): every quoted sentence above is on screen at 1440 in the retaken screenshots, and the queue rows now show the short status labels.

Found while building and fixed: question 3 was first answerable only by joining the queue title to orientation statement 3, so the queue got its own sentence; the full status wording forced three-line rows, so the queue uses short labels and 46px rows; channels were named in the order a row's links were read ("email and phone" on some rows), so they are always in the export's order; and the pointer to the Research view named the things this view leaves out.

## 10. Story

The landing of the Analyst view: six short sections read top to bottom, above the queue. Each is a numbered kicker, one headline sentence of at most 14 words, at most two supporting sentences, and one graphic with a caption. It exists because the queue alone is rows of facts: a first-time reader could not say what happened.

**Where the words and numbers come from.** Sentences are templates in `content/story.json`; every number in them is filled when the page is drawn. From the file on screen (`js/storydata.js` lists each key): the starting-set size, the 25 picks and their status, how many link directly, the two contrasted entries, and the three parts of the hidden set. From the report: the dataset sizes (`tables/configs.tex`, stored with their source in `story.json`) and the averages over the seven test runs (P@25 in `tables/vast_e1_test.tex` and `tables/icij_e1_test.tex`, via `analyst.json`). The VAST scenario is the challenge's own (the MC1 page and the reviewer guide, which says everything in it is fictitious) and is labelled as fictional with invented people. The ICIJ sentence paraphrases ICIJ's own description and disclaimer. Sources are recorded in `story.json`. A section whose numbers are missing is left out, never drawn with a gap.

**Layout.** One reading column, 720px at most, centred on a desktop and full width on a phone. On a 390 by 844 phone each section is between 326 and 744px tall, about one screen (the bottom line is 187px); the screenshot script fails above 900. No scroll hijacking and no motion.

**Graphics.** All use the status marks of section 3 (filled square, filled circle, hollow circle), ink lines and the two status colours.

| Section | Graphic | Notes |
|---|---|---|
| 1 The case | Two nested squares with three numerals | Area in proportion: every entry with a record, and the part the system looked at |
| 2 What the system was given | One square per member of the starting set | 19 on VAST, 146 on ICIJ |
| 3 What it did | The first 25 picks as 25 marks in queue order | One row on a desktop, five by five on a phone; each mark is a button |
| 4 The picture | Network map of the starting set and the 25 picks | Line thickness is records (square-root scale). A force layout run to rest from fixed starting positions, so it is the same on every load. On ICIJ only the 14 list entries that link to a pick are drawn, and the caption says how many are not |
| 5 Why a lead is not a finding | Two centred diagrams side by side | The entry in the middle, each directly linked member on a ring, a number for the records, one thickness scale for both |
| 6 What it missed | One bar in three parts | Solid, hatched and empty, so the parts differ in pattern as well as colour |

**Which run is shown, and what the text may say about it.** The run on screen is the test draw where the model has its highest ranking score over the whole ranking (AP in the paper). That is not the same as the most hidden positives in the first 25. On VAST the shown draw has 13 of 25 and two other test draws have 14, so the text says "the run whose ranking as a whole scored highest" and gives the range, 6 to 14. On ICIJ the shown draw is highest on both, 4 of 25 in a range of 1 to 4, so the text says "the model's best". The range and the simple rule's count on the shown run are stored in `content/analyst.json` with the `results.json` keys as their source. `scripts/validate_viewer.py` recomputes them and fails if any viewer text calls the shown run the best while its count is below the maximum.

**Bottom line.** After section 6 and before "Explore the queue yourself": the kicker "Bottom line" in full ink with no number badge, then two sentences in the supporting-text style in full ink, under the same top rule as a section. No graphic. Text is `bottom_line` in `content/story.json`, filled from the same placeholders; it is left out if a number is missing, and `check_story.mjs` fails on an unfilled placeholder.

**Map labels.** Pick numbers are placed in pick order. Each goes upper right of its node; if its box overlaps a number already placed or another node's mark, the lower right, lower left and upper left are tried, and if none is free the number is hidden until that pick is selected. The selected pick's ring counts as its mark. At 390 wide one number is hidden on each testbed; at 1440 none. The screenshot script fails if two shown numbers overlap.

**The two contrasted entries are chosen by rule, never by id:** the first pick that is a hidden positive, and the highest-placed pick that is not in the answer key. On VAST that is pick 1 (91 records with 5 known members) beside pick 9 (one record with each of 9). On ICIJ it is pick 3 beside pick 1, and the two diagrams are the same shape: 2 officer links each. That is the point of the section there.

**Selecting.** A pick in section 3 or in the map selects that entry in the queue and the evidence panel below, and a line under the graphic names it with a "See it in the queue below" control. The page does not move until the reader uses that control. On a phone it does not open the evidence sheet.

**Privacy.** A mark carries a name only where the file has one, and the file has one only for a node on the sanctions list. Unlisted picks are their node type and id in every label, tooltip and accessible name.

**Checks.** `scripts/check_story.mjs` (run by the validator) builds the headlines with the page's own code and fails if one has more than 14 words or is not one sentence, if a section has more than two supporting sentences, if the three parts do not add up to the hidden set, if the contrasted entries break the rule, or if a pick is not at its place in the queue. The screenshot script fails if a section is over about one screen on a phone, if a label in a graphic is under 10px, if the first headline is not on the landing screen, or if selecting a pick in the map does not select it in the queue.

**The six headlines, VAST 2020** (draw 8, from `screenshots/vast2020-story-1-390.png` to `-6-390.png` and the 1440 set):

1. A fictional case: find the group that accidentally caused a global internet outage.
2. The system was given 19 known members and nothing else.
3. It ranked everyone else, and 13 of its first 25 picks were hidden members.
4. All 25 picks are in direct contact with known members.
5. A lead is not a finding: pick 9 is not in the answer key.
6. 43 of the 74 hidden members were out of the system's reach.

**The six headlines, ICIJ** (draw 5, from `screenshots/icij-story-1-390.png` to `-6-390.png` and the 1440 set):

1. The case: real leaked offshore company records and entities on a sanctions list.
2. The system was given 146 entities on a sanctions list as its starting set.
3. It ranked the other records; 4 of its first 25 were hidden listed entities.
4. 23 of the 25 picks link directly to entities on the sanctions list.
5. A lead is not a finding: pick 1 is not on the list.
6. 97 of the 146 hidden listed entities could not be reached at all.

**Acceptance test.** Someone who reads only the six headlines in order can retell six things. Checked against the screenshots above, headline by headline:

| Question | VAST headline | ICIJ headline | Verdict |
|---|---|---|---|
| What was the case? | 1 | 1 | Yes. VAST says it is fictional and what is sought. ICIJ names the two sources; that the task is to find other listed entities is only in the supporting sentence |
| What was known? | 2 | 2 | Yes |
| What did the system do? | 3, first half | 3, first half | Yes: it ranked everyone or everything else |
| How did it turn out? | 3, second half | 3, second half | Yes for this run. How the run compares is in the two sentences directly under the headline, not in it: the range over the 7 test runs, the average, which run is shown, and what the simple rule got on this run and on average |
| Why is a lead not a finding? | 5 | 5 | Partly. The headline gives the fact (a high pick is not in the answer key or not on the list); the reason is carried by the two diagrams and the supporting sentences |
| What did it miss? | 6 | 6 | Yes |

Headline 4 answers none of the six on its own; it says what the picks have in common and introduces the map. The two weak spots, stated plainly: the headlines alone report one run without its context, and headline 5 states the case without the reason. The bottom line after section 6 repeats the context in one sentence.

## 11. Status

Built, on both testbeds, in two views. Analyst view (the default): the six-section story (section 10), then under "Explore the queue yourself" (section 9) the strip and glossary, orientation, trust panel, review queue, evidence in plain words. Research view: header and testbed selector, ranked list with true ranks and denominators, retention line, evidence panel (path diagram, other links, per-method table), convergence panel, methods and caveats panel with `content/methods.json`. The ICIJ view uses its own status labels and shows a name only where the file carries one.

Checked in rendered screenshots (`scripts/screenshot_viewer.py`): both views of both testbeds at 1440 and 1024 wide (the Analyst view, and the Research view's bench, convergence and methods panels), plus 1920, a tablet at 820 and a phone at 390, the glossary open, an entry with no exported path, a two-link path, another method and the all-types scope, and every story section at 390 and 1440 wide with the landing screen and a pick selected in the map. The script fails on a console error, a request to another host, sideways page scroll, the context line naming the other testbed, an Analyst view that fails the acceptance test at 1440, shows a method name, score, belief or weight, cuts off a status label, or shows fewer than ten queue rows at 1440 by 850 with its panels collapsed.

Found in screenshots and fixed, so they are not reintroduced:

- Ties ranked at the smallest rank drew a fully tied baseline at rank 1 on every row. Ties are ranges.
- Ranking the exported rows against each other understated ranks under every method but the file's (434 shown, 3,061 true). Ranks come from the file.
- Two columns at 820 wide overran. Single column below 1024.
- ICIJ status labels were cut off in the list and wrapped to four lines in the links table. They get a wider column (taken from the strip), two-line rows on a narrow two-column bench, and sit under the node in the links table.
- On a three-node path, edge text collided with node labels. Edge facts go above the line and node facts below; under 170px per segment the path is vertical.
- A long tie range overflowed the rank column. It is 102px.

Not built: nothing in the brief is outstanding. Not done: no deployment; no automated test of the JavaScript beyond the screenshot run. Keyboard use (arrow, page, Home and End keys in either list, Escape closes the sheet) was exercised once by hand in a browser for both views, with the evidence panel following the selection; it is not part of the screenshot run.

