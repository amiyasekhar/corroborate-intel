// The guided story at the top of the Analyst view: six short sections, each one headline,
// one or two supporting sentences and one graphic. Plain words only: no method names, scores,
// beliefs or weights. Every number is computed from the viewer file (js/storydata.js) or is a
// report number with its source (content/story.json, content/analyst.json).
//
// Motion: none. The map uses a force layout that is run to rest before it is drawn, from
// D3's fixed starting positions, so it is the same picture on every load.

import { fmtInt, esc } from "./format.js";
import { statusKey } from "./labels.js";
import { storyFacts, storyVars, storyNums, fillText, storyHeadlines, directLinks } from "./storydata.js";
import { whySentence, entryLabel } from "./plain.js";

const d3 = window.d3;

/** Draw a status mark: a filled square, a filled circle or a hollow circle (never colour alone). */
function svgMark(g, status, r) {
  const sk = statusKey(status);
  if (sk === "seed") g.append("rect").attr("x", -r).attr("y", -r).attr("width", 2 * r).attr("height", 2 * r).attr("class", "g-seed");
  else g.append("circle").attr("r", sk === "held" ? r : r - 1).attr("class", sk === "held" ? "g-held" : "g-none");
}

/**
 * One entry in the centre and every member of the starting set it links to directly, on a
 * ring around it. Line thickness is the number of records (square-root scale up to opts.max,
 * so two diagrams drawn with the same max can be compared). The number beside each mark is
 * its records.
 */
export function drawEgo(svgEl, opts) {
  const { status, links, max } = opts;
  const width = Math.max(140, Math.floor(svgEl.getBoundingClientRect().width || svgEl.parentNode.clientWidth));
  const size = Math.min(width, opts.maxSize || 300);
  const svg = d3.select(svgEl);
  svg.selectAll("*").remove();
  svg.attr("viewBox", `0 0 ${width} ${size}`).attr("height", size);
  const cx = width / 2;
  const cy = size / 2;
  const R = size / 2 - 26;
  const n = links.length;
  const w = d3.scaleSqrt().domain([1, Math.max(2, max)]).range([1, size < 200 ? 6 : 8]).clamp(true);
  const pts = links.map((l, k) => {
    const a = -Math.PI / 2 + (2 * Math.PI * k) / Math.max(n, 1);
    return { ...l, x: cx + R * Math.cos(a), y: cy + R * Math.sin(a), lx: cx + (R + 15) * Math.cos(a), ly: cy + (R + 15) * Math.sin(a) };
  });
  svg.selectAll("line").data(pts).join("line").attr("class", "e-line")
    .attr("x1", cx).attr("y1", cy).attr("x2", (d) => d.x).attr("y2", (d) => d.y).attr("stroke-width", (d) => w(d.records));
  const g = svg.selectAll("g.e-seed").data(pts).join("g").attr("class", "e-seed").attr("transform", (d) => `translate(${d.x},${d.y})`);
  g.each(function () { svgMark(d3.select(this), "seed", n > 12 ? 4.5 : 6); });
  g.append("title").text((d) => `${d.label}: ${fmtInt(d.records)} record${d.records === 1 ? "" : "s"}`);
  svg.selectAll("text.e-n").data(pts).join("text").attr("class", "e-n d-num")
    .attr("x", (d) => d.lx).attr("y", (d) => d.ly + 4).attr("text-anchor", "middle").text((d) => fmtInt(d.records));
  const c = svg.append("g").attr("transform", `translate(${cx},${cy})`);
  c.append("circle").attr("r", 13).attr("class", "e-halo");
  svgMark(c, status, 8);
}

function scaleFigure(f, nums, words) {
  // Area in proportion: the outer square is every entry with a record (report), the inner
  // square the entries the system looked at on this run (file). Never drawn under 3 units.
  const S = 200;
  const side = Math.max(3, S * Math.sqrt(f.looked / nums.nodes.value));
  const label = `${fmtInt(nums.nodes.value)} ${words.scale_nodes}. ${fmtInt(f.looked)} ${words.scale_looked}.`;
  return `<div class="scale">`
    + `<svg class="scale__sq" viewBox="0 0 ${S} ${S}" role="img" aria-label="${esc(label)}">`
    + `<rect class="scale__all" x="0.5" y="0.5" width="${S - 1}" height="${S - 1}"/>`
    + `<rect class="scale__looked" x="0.5" y="${(S - side - 0.5).toFixed(1)}" width="${side.toFixed(1)}" height="${side.toFixed(1)}"/></svg>`
    + `<dl class="scale__facts">`
    + `<div><dt class="mono">${fmtInt(nums.nodes.value)}</dt><dd>${esc(words.scale_nodes)}</dd></div>`
    + `<div><dt class="mono">${fmtInt(nums.records.value)}</dt><dd>${esc(words.scale_records)}</dd></div>`
    + `<div><dt class="mono">${fmtInt(f.looked)}</dt><dd>${esc(words.scale_looked)}</dd></div>`
    + `</dl></div>`;
}

function marksFigure(f, words) {
  const cls = f.seeds > 40 ? " marks--small" : "";
  return `<div class="marks${cls}" role="img" aria-label="${fmtInt(f.seeds)} marks, one for each ${esc(words.seed_mark)}">`
    + `<i class="mark mark--seed"></i>`.repeat(f.seeds) + `</div>`;
}

function pickLabel(r, k, words) {
  return `Pick ${k + 1}: ${entryLabel(r)}, ${words.status_short[r.status]}`;
}

function picksFigure(f, words) {
  const items = f.picks.map((r, k) => {
    const sk = statusKey(r.status);
    return `<li><button type="button" class="pick" data-node="${r.node}" aria-pressed="false" aria-label="${esc(pickLabel(r, k, words))}" title="${esc(pickLabel(r, k, words))}">`
      + `<i class="mark mark--${sk}"></i><span class="pick__n mono">${k + 1}</span></button></li>`;
  }).join("");
  return `<ol class="picks">${items}</ol>`
    + `<ul class="legend">`
    + `<li><i class="mark mark--held"></i><b class="mono">${fmtInt(f.heldPicks)}</b> ${esc(words.hidden_short)}</li>`
    + `<li><i class="mark mark--none"></i><b class="mono">${fmtInt(f.notHits)}</b> ${esc(words.none_short)}</li>`
    + `</ul><p class="story-picked" aria-live="polite"></p>`;
}

function mapFigure(words, max) {
  const w = (r) => d3.scaleSqrt().domain([1, Math.max(2, max)]).range([0.75, 7]).clamp(true)(r).toFixed(2);
  const line = (r) => `<svg class="legend__line" viewBox="0 0 28 10" aria-hidden="true"><line x1="1" y1="5" x2="27" y2="5" stroke-width="${w(r)}"/></svg>`;
  return `<svg class="map diagram" id="story-map" role="group" aria-label="Network map of the starting set and the first 25 picks"></svg>`
    + `<ul class="legend">`
    + `<li><i class="mark mark--seed"></i>${esc(words.map_seed)}</li>`
    + `<li><i class="mark mark--held"></i>${esc(words.status_short["held-out positive"])}</li>`
    + `<li><i class="mark mark--none"></i>${esc(words.status_short.unlabelled)}</li>`
    + `<li>${line(1)}${esc(words.map_line_one)}</li>`
    + `<li>${line(max)}${esc(fillText(words.map_line_many, { max: fmtInt(max) }))}</li>`
    + `</ul><p class="story-picked" aria-live="polite"></p>`;
}

function egoCard(which, entry, role, testbed, words) {
  const r = entry.row;
  const sk = statusKey(r.status);
  return `<div class="ego-card">`
    + `<p class="label">${esc(role)}</p>`
    + `<svg class="ego diagram" data-ego="${which}" role="img" aria-label="${esc(`${entryLabel(r)}. ${whySentence(testbed, r, words)}`)}"></svg>`
    + `<p class="ego__who"><span class="${r.name ? "" : "mono"}">${esc(entryLabel(r))}</span></p>`
    + `<p class="ego__status status--${sk}"><i class="mark mark--${sk}"></i>Pick ${entry.pos}, ${esc(words.status_short[r.status])}</p>`
    + `<p class="ego__counts">${esc(whySentence(testbed, r, words))}</p>`
    + `</div>`;
}

function barFigure(f, words) {
  const seg = (cls, n) => (n > 0 ? `<span class="bar__seg bar__seg--${cls}" style="flex:${n} 0 0"></span>` : "");
  const row = (cls, n, text) => `<li><i class="swatch swatch--${cls}"></i><b class="mono">${fmtInt(n)}</b> ${esc(text)}</li>`;
  const label = `${fmtInt(f.hits)} ${words.bar_top}, ${fmtInt(f.lower)} ${words.bar_lower}, ${fmtInt(f.outside)} ${words.bar_outside}`;
  return `<div class="bar" role="img" aria-label="${esc(label)}">${seg("top", f.hits)}${seg("lower", f.lower)}${seg("outside", f.outside)}</div>`
    + `<ul class="legend legend--stack">${row("top", f.hits, words.bar_top)}${row("lower", f.lower, words.bar_lower)}${row("outside", f.outside, words.bar_outside)}</ul>`;
}

/** Positions for the map, computed once per file: a force layout run to rest, then fitted to a unit box. */
function mapLayout(f, raw) {
  const st = raw.story_subgraph;
  const nodes = [
    ...f.drawnSeeds.map((s) => ({ node: s.node, status: "seed", name: s.name || null, type: s.type, pick: 0 })),
    ...f.picks.map((r, k) => ({ node: r.node, status: r.status, name: r.name || null, type: r.type, pick: k + 1, row: r })),
  ];
  const ids = new Set(nodes.map((d) => d.node));
  const links = st.edges.filter((e) => ids.has(e.source) && ids.has(e.target)).map((e) => ({ source: e.source, target: e.target, records: e.records }));
  const max = links.reduce((m, e) => Math.max(m, e.records), 1);
  // Pairs with more records pull harder, so repeated contact reads as closeness.
  const sim = d3.forceSimulation(nodes)
    .force("link", d3.forceLink(links).id((d) => d.node).distance(46).strength((l) => 0.03 + 0.35 * Math.sqrt(l.records / max)))
    .force("charge", d3.forceManyBody().strength(-220))
    .force("x", d3.forceX().strength(0.08))
    .force("y", d3.forceY().strength(0.08))
    .force("collide", d3.forceCollide(21))
    .stop();
  for (let i = 0; i < 400; i += 1) sim.tick();
  const ex = d3.extent(nodes, (d) => d.x);
  const ey = d3.extent(nodes, (d) => d.y);
  for (const d of nodes) {
    d.u = ex[1] > ex[0] ? (d.x - ex[0]) / (ex[1] - ex[0]) : 0.5;
    d.v = ey[1] > ey[0] ? (d.y - ey[0]) / (ey[1] - ey[0]) : 0.5;
  }
  return { nodes, links, max };
}

function drawMap(svgEl, layout, words, selected, onPick) {
  const width = Math.max(280, Math.floor(svgEl.getBoundingClientRect().width || svgEl.parentNode.clientWidth));
  const height = Math.round(Math.min(Math.max(width * 0.82, 300), 520));
  const pad = 18;
  const svg = d3.select(svgEl);
  svg.selectAll("*").remove();
  svg.attr("viewBox", `0 0 ${width} ${height}`).attr("height", height);
  const X = (d) => pad + d.u * (width - 2 * pad);
  const Y = (d) => pad + d.v * (height - 2 * pad);
  const w = d3.scaleSqrt().domain([1, Math.max(2, layout.max)]).range([0.75, 7]).clamp(true);
  svg.append("g").selectAll("line").data(layout.links).join("line")
    .attr("class", (d) => `m-edge${selected !== null && (d.source.node === selected || d.target.node === selected) ? " is-on" : ""}`)
    .attr("x1", (d) => X(d.source)).attr("y1", (d) => Y(d.source)).attr("x2", (d) => X(d.target)).attr("y2", (d) => Y(d.target))
    .attr("stroke-width", (d) => w(d.records));
  const g = svg.append("g").selectAll("g").data(layout.nodes).join("g")
    .attr("class", (d) => `m-node${d.pick ? " m-pick" : ""}${d.node === selected ? " is-selected" : ""}`)
    .attr("transform", (d) => `translate(${X(d)},${Y(d)})`);
  g.filter((d) => d.pick > 0).append("circle").attr("class", "m-hit").attr("r", 15);
  g.each(function (d) { svgMark(d3.select(this), d.status, d.pick ? 7 : 5.5); });
  // Pick numbers, placed in pick order. A label goes upper right of its node; if its box
  // overlaps a label already placed or another node's mark, the other three corners are tried,
  // and if none is free the label is hidden until its pick is selected.
  const CH = 6.4, LH = 11, R = 8; // character width and line height at 10.5px mono; mark half-size
  const hit = (a, b) => a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;
  // the selected pick has a ring of radius 15 around it, so it takes more room and its own label sits further out
  const room = (d) => (d.node === selected ? 16 : R);
  const marks = layout.nodes.map((d) => ({ node: d.node, x0: X(d) - room(d), x1: X(d) + room(d), y0: Y(d) - room(d), y1: Y(d) + room(d) }));
  const placed = [];
  const corners = [[1, -1], [1, 1], [-1, 1], [-1, -1]];
  for (const d of layout.nodes.filter((n) => n.pick > 0).sort((a, b) => a.pick - b.pick)) {
    const tw = CH * String(d.pick).length;
    const ox = d.node === selected ? 13 : 9, oy = d.node === selected ? 12 : 8;
    const boxAt = ([sx, sy]) => {
      const x0 = X(d) + (sx > 0 ? ox : -ox - tw);
      const y0 = Y(d) + (sy < 0 ? -oy - LH + 2 : oy);
      return { x0, x1: x0 + tw, y0, y1: y0 + LH, sx, sy };
    };
    const free = (b) => b.x0 >= 0 && b.x1 <= width && b.y0 >= 0 && b.y1 <= height
      && !placed.some((p) => hit(b, p)) && !marks.some((m) => m.node !== d.node && hit(b, m));
    const box = corners.map(boxAt).find(free);
    d.label = { ...(box || boxAt(corners[0])), hidden: !box, ox, oy };
    if (box) placed.push(box);
  }
  g.filter((d) => d.pick > 0).append("text")
    .attr("class", (d) => `m-n${d.label.hidden ? " is-hidden" : ""}`)
    .attr("text-anchor", (d) => (d.label.sx > 0 ? "start" : "end"))
    .attr("x", (d) => (d.label.sx > 0 ? d.label.ox : -d.label.ox)).attr("y", (d) => (d.label.sy < 0 ? -d.label.oy : d.label.oy + LH - 2))
    .text((d) => d.pick);
  g.filter((d) => d.pick === 0).append("title").text((d) => (d.name ? `${d.name}: ${words.map_seed}` : `${d.type} ${d.node}: ${words.map_seed}`));
  const picks = g.filter((d) => d.pick > 0);
  picks.attr("tabindex", 0).attr("role", "button").attr("aria-pressed", (d) => String(d.node === selected))
    .attr("aria-label", (d) => pickLabel(d.row, d.pick - 1, words))
    .on("click", (ev, d) => onPick(d.row))
    .on("keydown", (ev, d) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); onPick(d.row); } });
  picks.append("title").text((d) => pickLabel(d.row, d.pick - 1, words));
}

/**
 * Render the story into `el`. Returns { redraw(), setSelected(node) }, or null when the file
 * or the text is missing (the queue below still works).
 *   sc  content/story.json block for the testbed     ac  content/analyst.json block
 *   onPick(row)  a pick was selected in a graphic     onJump()  go to the queue
 */
export function renderStory(el, model, sc, ac, testbed, onPick, onJump) {
  const f = sc && ac ? storyFacts(model.raw) : null;
  if (!f) {
    el.innerHTML = `<p class="state">The story for this dataset could not be drawn: the data file or its text is missing. `
      + `From the repository root run <code>python scripts/sync_viewer_data.py</code>. The queue below still works.</p>`;
    return null;
  }
  const words = { ...ac.words, ...sc.words };
  const vars = storyVars(f, storyNums(ac));
  const heads = storyHeadlines(f, sc.sections, vars);
  const layout = mapLayout(f, model.raw);
  const egoMax = Math.max(1, ...[f.a, f.b].filter(Boolean).flatMap((e) => directLinks(testbed, e.row).map((l) => l.records)));

  const figures = [
    () => scaleFigure(f, sc.numbers, words),
    () => marksFigure(f, words),
    () => picksFigure(f, words),
    () => mapFigure(words, layout.max),
    () => (f.a && f.b ? `<div class="egos">${egoCard("a", f.a, words.centre_a, testbed, words)}${egoCard("b", f.b, words.centre_b, testbed, words)}</div>` : null),
    () => barFigure(f, words),
  ];
  let html = `<p class="story__intro">One test run, told in six short sections. `
    + `<button class="linkish" type="button" data-jump>Skip to the queue</button></p>`;
  sc.sections.forEach((s, i) => {
    const fig = heads[i] ? figures[i]() : null;
    if (!fig) return; // a section whose numbers are missing is left out, never shown with a gap
    const support = s.support.map((t) => fillText(t, vars)).filter((t) => !/\{\w+\}/.test(t)).slice(0, 2);
    const caption = fillText(s.caption || "", vars);
    html += `<section class="step" id="story-${i + 1}" aria-labelledby="story-${i + 1}-h">`
      + `<p class="step__kicker"><span class="step__num mono">${i + 1}</span>${esc(s.kicker)}</p>`
      + `<h2 class="step__headline" id="story-${i + 1}-h">${esc(heads[i])}</h2>`
      + support.map((t) => `<p class="step__support">${esc(t)}</p>`).join("")
      + `<figure class="step__figure">${fig}${caption && !/\{\w+\}/.test(caption) ? `<figcaption>${esc(caption)}</figcaption>` : ""}</figure>`
      + `</section>`;
  });
  // Bottom line: two sentences, no number badge and no graphic. Left out if a number is missing.
  const bl = sc.bottom_line;
  const blText = bl ? bl.sentences.map((t) => fillText(t, vars)) : [];
  if (bl && blText.length && !blText.some((t) => /\{\w+\}/.test(t))) {
    html += `<section class="step step--bottom" id="story-bottom" aria-labelledby="story-bottom-k">`
      + `<p class="step__kicker" id="story-bottom-k">${esc(bl.kicker)}</p>`
      + blText.map((t) => `<p class="step__support">${esc(t)}</p>`).join("")
      + `</section>`;
  }
  el.innerHTML = html;

  let selected = null;
  const pick = (row) => onPick(row);
  const redraw = () => {
    const map = el.querySelector("#story-map");
    if (map) drawMap(map, layout, words, selected, pick);
    for (const [key, entry] of [["a", f.a], ["b", f.b]]) {
      const svg = el.querySelector(`[data-ego="${key}"]`);
      if (svg && entry) drawEgo(svg, { status: entry.row.status, links: directLinks(testbed, entry.row), max: egoMax, maxSize: 260 });
    }
  };
  const setSelected = (node) => {
    selected = node;
    const k = f.picks.findIndex((r) => r.node === node);
    el.querySelectorAll(".pick").forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.node) === node)));
    el.querySelectorAll(".story-picked").forEach((p) => {
      p.innerHTML = k < 0 ? "" : `Selected: <b class="${f.picks[k].name ? "" : "mono"}">${esc(entryLabel(f.picks[k]))}</b>, pick ${k + 1}. `
        + `<button class="linkish" type="button" data-jump>See it in the queue below</button>`;
    });
    const map = el.querySelector("#story-map");
    if (map) drawMap(map, layout, words, selected, pick);
  };
  el.onclick = (e) => {
    if (e.target.closest("[data-jump]")) { onJump(); return; }
    const b = e.target.closest(".pick");
    if (b) pick(model.rowByNode.get(Number(b.dataset.node)));
  };
  redraw();
  return { redraw, setSelected };
}
