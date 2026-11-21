// Analyst view: the same data as the Research view, in plain words for a first-time reader.
// It shows the file's own method only. No method names, scores, beliefs or weights appear here.

import { fmtInt, esc } from "./format.js";
import { statusKey } from "./labels.js";
import { drawPath, nodeInfo } from "./evidence.js";
import { drawEgo } from "./story.js";
import { directLinks } from "./storydata.js";
import { whySentence, linkCounts, linkDates, entryLabel, entryLabelLower, joinAnd, channelCounts, relCounts } from "./plain.js";

/** Replace {name} in a sentence from content/analyst.json. */
function fill(text, vars) {
  return text.replace(/\{(\w+)\}/g, (m, k) => (k in vars ? vars[k] : m));
}

/**
 * Values for the sentences. Two kinds, kept apart:
 *  - from the report: `numbers` in content/analyst.json, each copied from the table named in
 *    its `source` (docs/report/tables/vast_e1_test.tex and icij_e1_test.tex, column P@25) and
 *    checked against that table by scripts/validate_viewer.py. P@25 is a fraction of the first
 *    25 entries, so hits in 25 = P@25 x 25; one decimal keeps the table's three digits
 *    (0.480 x 25 = 12.0, 0.497 x 25 = 12.4, 0.097 x 25 = 2.4, 0.177 x 25 = 4.4).
 *  - from the viewer file on screen: seed count and held-out retention (graph.n_seeds or
 *    graph.n_seed_entities; graph.heldout_person_* on VAST; graph.retained_in_working_graph
 *    and n_heldout_entities on ICIJ).
 */
export function analystVars(model, c, ret) {
  const g = model.raw.graph;
  const hits = (p) => (p * 25).toFixed(1);
  const vars = {
    seeds: fmtInt(g.n_seed_entities !== undefined ? g.n_seed_entities : g.n_seeds),
    test_runs: String(c.numbers.test_runs.value),
    model_hits: hits(c.numbers.p_at_25_model.value),
    baseline_hits: hits(c.numbers.p_at_25_baseline.value),
  };
  if (ret) {
    vars.total = fmtInt(ret.total);
    vars.inside = fmtInt(ret.inGraph);
    vars.outside = fmtInt(ret.total - ret.inGraph);
  }
  return vars;
}

/** The one line a panel shows when it is collapsed. */
export function shortLine(text, vars) {
  const s = fill(text || "", vars);
  return /\{\w+\}/.test(s) ? "" : s;
}

export function renderBrief(titleEl, listEl, c, vars) {
  titleEl.textContent = c.orientation_title;
  listEl.innerHTML = c.orientation.map((s) => `<li>${esc(fill(s, vars))}</li>`).join("");
}

export function renderTrust(titleEl, listEl, c, vars) {
  titleEl.textContent = c.trust_title;
  // A sentence whose numbers are missing from the file is dropped, never shown with a gap.
  listEl.innerHTML = c.trust.map((s) => fill(s, vars)).filter((s) => !/\{\w+\}/.test(s)).map((s) => `<li>${esc(s)}</li>`).join("");
}

export function renderGlossary(el, c) {
  el.innerHTML = c.glossary.slice(0, 8).map(([term, text]) => `<div><dt>${esc(term)}</dt><dd>${esc(text)}</dd></div>`).join("");
}

/** Queue position under the file's method: a number, or a range when the score is tied. */
function position(row, ctx) {
  const r = row.ranks[ctx.model.fileMethod][ctx.scope];
  if (!r) return { html: "&ndash;", text: "not in the queue" };
  if (r[0] === r[1]) return { html: fmtInt(r[0]), text: fmtInt(r[0]) };
  return { html: `${fmtInt(r[0])}<i>&ndash;</i>${fmtInt(r[1])}`, text: `${fmtInt(r[0])} to ${fmtInt(r[1])} (tied)` };
}

/** One queue row. `list` is the RankedList; its ctx is { model, testbed, scope, words }. */
export function analystRowHtml(r, k, list) {
  const ctx = list.ctx;
  const { model, testbed, words } = ctx;
  const sk = statusKey(r.status);
  const pos = position(r, ctx);
  const s = r.seed_links || { n_seeds_direct: 0, records: 0 };
  const why = whySentence(testbed, r, words);
  const hasPath = model.pathByTarget.has(r.node);
  // The queue shows the short status label; the full wording is in the row's accessible name,
  // in the evidence panel and in the glossary.
  const label = `Position ${pos.text}. ${entryLabel(r)}, ${words.status[r.status]}. ${why}`;
  return `<div class="arow" role="option" id="arow-${r.i}" data-i="${r.i}" data-path="${hasPath ? 1 : 0}"`
    + ` aria-selected="${r.i === list.selected}" aria-posinset="${k + 1}" aria-setsize="${list.items.length}" aria-label="${esc(label)}"`
    + ` style="transform:translateY(${k * list.rowH}px)">`
    + `<span class="arow__pos mono">${pos.html}</span>`
    + `<span class="arow__entry"><span class="arow__name${r.name ? "" : " mono"}">${esc(entryLabel(r))}</span>`
    + `<span class="arow__status status--${sk}" title="${esc(words.status[r.status])}"><span class="glyph glyph--${sk}"></span>${esc(words.status_short[r.status])}</span></span>`
    + `<span class="arow__why">${esc(why)}</span>`
    + `<span class="arow__n mono" data-label="${esc(words.linked_head)}">${fmtInt(s.n_seeds_direct)}</span>`
    + `<span class="arow__n mono" data-label="${esc(words.records_head)}">${fmtInt(s.records)}</span>`
    + `</div>`;
}

/**
 * What to draw for a row. An entry with direct links to the starting set gets all of them,
 * as one centred diagram; an entry with none keeps the exported path, when the file has one.
 */
function evidenceFor(model, row, testbed) {
  const links = directLinks(testbed, row);
  if (links.length) return { kind: "direct", links };
  const path = model.pathByTarget.get(row.node);
  if (path) return { kind: "path", path };
  const st = row.seed_links && row.seed_links.strongest;
  if (!st) return null;
  return {
    kind: "strongest",
    path: { path: [st.seed, row.node], path_beliefs: [null, null], steps: [{ from: st.seed, to: row.node, records: st.records, channels: st.channels, rel_types: st.rel_types }] },
  };
}

function seedPhrase(testbed, seed, words) {
  return testbed === "icij"
    ? `${entryLabelLower(seed)}, which is on the sanctions list,`
    : `${words.seed_one} ${seed.node}`;
}

/** "21 records: 12 phone calls and 9 emails", or "3 phone calls", or "1 officer link dated 2010". */
function linkSentence(step) {
  const parts = linkCounts(step);
  const dates = linkDates(step);
  if (step.channels && parts.length > 1) return `${fmtInt(step.records)} records: ${joinAnd(parts)}`;
  return `${joinAnd(parts)}${dates ? ` ${dates}` : ""}`;
}

function totalsSentence(testbed, row, words) {
  const s = row.seed_links;
  if (!s || s.n_seeds_direct === 0) return whySentence(testbed, row, words);
  const who = `${fmtInt(s.n_seeds_direct)} ${s.n_seeds_direct === 1 ? words.seed_one : words.seed_many}`;
  if (testbed === "icij") return `In total it is directly linked to ${who}: ${joinAnd(relCounts(s.rel_types))}.`;
  return `In total it has direct contact with ${who}: ${fmtInt(s.records)} record${s.records === 1 ? "" : "s"} (${joinAnd(channelCounts(s.channels))}).`;
}

/** The written-out list under the centred diagram: one line per member of the starting set. */
function directList(testbed, ev, words) {
  const shown = ev.links.slice(0, 20);
  const items = shown.map((l) => `<li><span class="glyph glyph--seed"></span><span class="${l.name ? "" : "mono"}">${esc(l.label)}</span>`
    + `: ${esc(joinAnd(linkCounts(l)))}${testbed === "icij" && l.records !== l.rel_types.length ? `, ${fmtInt(l.records)} records` : ""}</li>`).join("");
  const more = ev.links.length - shown.length;
  return `<div class="section"><span class="label">${esc(words.direct_head || "Its direct links")}</span><ul class="also">${items}</ul>`
    + (more > 0 ? `<p class="caption">And ${fmtInt(more)} more.</p>` : "") + `</div>`;
}

function alsoLinked(model, testbed, row, ev, words) {
  if (!model.subNodes.has(row.node)) return "";
  const onPath = new Set();
  if (ev && ev.path) for (const s of ev.path.steps) onPath.add(`${Math.min(s.from, s.to)}-${Math.max(s.from, s.to)}`);
  const links = [];
  for (const e of model.subEdges) {
    if (e.source !== row.node && e.target !== row.node) continue;
    if (onPath.has(`${Math.min(e.source, e.target)}-${Math.max(e.source, e.target)}`)) continue;
    const other = nodeInfo(model, e.source === row.node ? e.target : e.source);
    if (ev && ev.kind === "direct" && other.status === "seed") continue; // already in the list of direct links
    links.push({ e, other });
  }
  if (!links.length) return "";
  links.sort((a, b) => b.e.records - a.e.records || b.e.weight - a.e.weight);
  const shown = links.slice(0, 4);
  const items = shown.map(({ e, other }) => {
    const sk = statusKey(other.status);
    return `<li><span class="glyph glyph--${sk}"></span><span class="${other.name ? "" : "mono"}">${esc(entryLabel(other))}</span>`
      + ` <span class="status--${sk}">${esc(words.status[other.status])}</span>: ${esc(joinAnd(linkCounts(e)))}</li>`;
  }).join("");
  const more = links.length - shown.length;
  return `<div class="section"><span class="label">Also linked to</span><ul class="also">${items}</ul>`
    + `<p class="caption">${more > 0 ? `And ${fmtInt(more)} more. ` : ""}These are links to other entries that have a path in this file, not a full list of its contacts.</p></div>`;
}

export function renderAnalystEvidence(body, metaEl, ctx, row, onResearch) {
  const { model, testbed, words, n } = ctx;
  if (!row) {
    metaEl.textContent = "";
    body.innerHTML = `<p class="state">Select an entry in the review queue to see the records that connect it to the starting set.</p>`;
    return;
  }
  const sk = statusKey(row.status);
  const pos = position(row, ctx);
  const ev = evidenceFor(model, row, testbed);
  metaEl.textContent = "";

  let lead;
  let note = "";
  if (ev && ev.kind === "direct") {
    // Every direct link at once: the sentence gives the totals, the diagram one line per member.
    const s = row.seed_links;
    const who = `${fmtInt(s.n_seeds_direct)} ${s.n_seeds_direct === 1 ? words.seed_one : words.seed_many}`;
    if (testbed === "icij") {
      const nLinks = Object.values(s.rel_types).reduce((a, b) => a + b, 0);
      lead = `${entryLabel(row)} is directly linked to ${who}: ${joinAnd(relCounts(s.rel_types))}${s.records === nLinks ? "" : `, ${fmtInt(s.records)} records`}.`;
    } else {
      lead = `${entryLabel(row)} has direct contact with ${who}: ${fmtInt(s.records)} record${s.records === 1 ? "" : "s"} (${joinAnd(channelCounts(s.channels))}).`;
    }
    note = words.direct_note;
  } else if (ev) {
    const seed = nodeInfo(model, ev.path.path[0]);
    const verb = testbed === "icij" ? "is linked to" : "is connected to";
    if (ev.path.steps.length === 1) {
      lead = `${entryLabel(row)} ${verb} ${seedPhrase(testbed, seed, words)} by ${linkSentence(ev.path.steps[0])}.`;
    } else {
      const via = ev.path.path.slice(1, -1).map((id) => entryLabelLower(nodeInfo(model, id)));
      lead = `${entryLabel(row)} ${verb} ${seedPhrase(testbed, seed, words)} ${words.via} ${joinAnd(via)}. Each link is shown below.`;
    }
    note = ev.kind === "path" ? "This is the closest connection the system found." : "This is its strongest direct link.";
  } else {
    lead = `${entryLabel(row)} has no direct link to the starting set.`;
    note = "The file does not say through whom it is connected.";
  }

  const inQueue = Boolean(row.ranks[model.fileMethod][ctx.scope]);
  let html = `<div class="node-head">`
    + `<h3 class="${row.name ? "is-name" : ""}">${esc(entryLabel(row))}</h3>`
    + `<div class="facts">`
    + (inQueue ? `<span>Position <b class="mono">${pos.html}</b> of ${fmtInt(n)} ${esc(words.entries)} ranked</span>` : "")
    + `<span class="status--${sk}"><span class="glyph glyph--${sk}"></span>${esc(words.status[row.status])}</span>`
    + `</div></div>`;

  html += `<div class="section"><p class="lead">${esc(lead)}</p>`;
  if (ev) html += `<svg class="diagram${ev.kind === "direct" ? " ego" : ""}" id="a-diagram" role="img" aria-label="${esc(lead)}"></svg>`;
  html += ev && ev.kind === "direct"
    ? `<p class="caption">${esc(note)}</p></div>${directList(testbed, ev, words)}`
    : `<p class="caption">${esc(note)} ${esc(totalsSentence(testbed, row, words))}</p></div>`;
  html += alsoLinked(model, testbed, row, ev, words);
  html += `<div class="section section--foot"><p class="caption">Position is an order, not a measure of certainty. `
    + `<button class="linkish" type="button" data-research>The full technical detail for this entry is in the Research view.</button></p></div>`;
  body.innerHTML = html;
  body.querySelector("[data-research]").addEventListener("click", onResearch);
  if (ev) drawAnalystPath(body.querySelector("#a-diagram"), ctx, ev, row);
}

export function redrawAnalystPath(body, ctx, row) {
  const svg = body.querySelector("#a-diagram");
  if (!svg || !row) return;
  const ev = evidenceFor(ctx.model, row, ctx.testbed);
  if (ev) drawAnalystPath(svg, ctx, ev, row);
}

function drawAnalystPath(svgEl, ctx, ev, row) {
  const { model, testbed, words } = ctx;
  if (ev.kind === "direct") {
    drawEgo(svgEl, { status: row.status, links: ev.links, max: Math.max(...ev.links.map((l) => l.records)), maxSize: 240 });
    return;
  }
  drawPath(svgEl, model, testbed, ev.path, {
    belief: false,
    role: (d, n) => (d.k === 0 ? words.role_seed : (d.k === n - 1 ? words.selected : "through")),
    status: (d) => (d.status === "seed" ? "given to the system" : words.status[d.status]),
    top: (s) => linkCounts(s),
    facts: (s) => (linkDates(s) ? [linkDates(s)] : []),
  });
}
