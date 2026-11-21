// Detail panel for the selected node: header, evidence path, other exported links, method table.

import { fmtInt, fmtScore, fmtBelief, fmtWeight, fmtCost, esc } from "./format.js";
import { statusLabel, statusKey, typeLabel, methodGloss } from "./labels.js";
import { rankText } from "./list.js";

const d3 = window.d3;

export function renderEvidence(body, metaEl, ctx, row) {
  const { model, method, scope, n, testbed, noun } = ctx;
  if (!row) {
    metaEl.textContent = "";
    body.innerHTML = `<p class="state">Select a row in the ranked list to see its evidence path and its rank under each method.</p>`;
    return;
  }
  const path = model.pathByTarget.get(row.node) || null;
  const rk = rankText(row, method.name, scope);
  const sk = statusKey(row.status);
  metaEl.textContent = path ? `${path.steps.length} hop${path.steps.length === 1 ? "" : "s"} from nearest seed` : "";

  const title = row.name
    ? `${esc(row.name)} <span class="type">${esc(typeLabel(row.type))} ${row.node}</span>`
    : `<span class="type">${esc(typeLabel(row.type))}</span> ${row.node}`;

  const rankFact = row.ranks[method.name][scope]
    ? `Rank <b class="mono">${rk.html}</b>${rk.tied ? " (tied)" : ""} of ${fmtInt(n)} ${esc(noun)} under <span class="mono">${esc(method.name)}</span>`
    : (row.status === "seed" ? "Seed: clamped, not ranked" : "Outside the current scope, not ranked");

  let html = `<div class="node-head">`
    + `<h3>${title}</h3>`
    + `<div class="facts">`
    + `<span class="status--${sk}"><span class="glyph glyph--${sk}"></span>${esc(statusLabel(testbed, row.status))}</span>`
    + `<span>${rankFact}</span>`
    + `<span>Corroboration score <b class="mono">${fmtScore(method, row.scores[method.name])}</b></span>`
    + `</div></div>`;

  html += `<div class="section"><span class="label">Evidence path from the nearest seed</span>`;
  if (path) {
    html += `<svg class="diagram" id="diagram" role="img" aria-label="${esc(pathSentence(model, testbed, path))}"></svg>`
      + `<div class="pathfacts">`
      + `<span>Path cost <b class="mono">${fmtCost(path.cost)}</b></span>`
      + `<span><b class="mono">${fmtInt(path.nodes_expanded)}</b> nodes expanded by the search</span>`
      + `<span>Beliefs and weights are those of <span class="mono">${esc(model.fileMethod)}</span></span>`
      + `</div>`;
    if (path.sentence) html += `<p class="caption">${esc(path.sentence)}</p>`;
  } else {
    html += `<p class="prose">No evidence path was exported for this node. The export holds paths for the `
      + `${model.pathByTarget.size} highest-ranked ${esc(noun)} under <span class="mono">${esc(model.fileMethod)}</span> on this draw; `
      + `they carry the path mark in the list.</p>`;
  }
  html += `</div>`;

  html += otherLinksHtml(model, testbed, row, path);
  html += methodTableHtml(ctx, row);
  body.innerHTML = html;
  if (path) drawPath(body.querySelector("#diagram"), model, testbed, path);
}

/** Redraw the diagram at the panel's current width. */
export function redrawPath(body, ctx, row) {
  const svg = body.querySelector("#diagram");
  if (!svg || !row) return;
  const path = ctx.model.pathByTarget.get(row.node);
  if (path) drawPath(svg, ctx.model, ctx.testbed, path);
}

export function nodeInfo(model, id) {
  const n = model.subNodes.get(id) || model.rowByNode.get(id) || { node: id, type: "node", status: "unlabelled" };
  return n;
}

function nodeName(n) {
  // A name only where the file carries one (privacy rule); otherwise node type and id.
  return n.name ? n.name : `${typeLabel(n.type)} ${n.node}`;
}

function stepDates(step) {
  const years = [...new Set((step.start_dates || []).filter(Boolean).map((d) => String(d).slice(-4)))];
  return years.length ? `dated ${years.join(", ")}` : "";
}

function edgeParts(step) {
  if (step.channels) return Object.entries(step.channels).map(([k, v]) => `${typeLabel(k)} ×${v}`);
  if (step.rel_types) {
    const counts = new Map();
    for (const t of step.rel_types) counts.set(t, (counts.get(t) || 0) + 1);
    return [...counts].map(([k, v]) => `${typeLabel(k)} ×${v}`);
  }
  return [];
}

function pathSentence(model, testbed, path) {
  const names = path.path.map((id) => {
    const n = nodeInfo(model, id);
    return `${nodeName(n)} (${statusLabel(testbed, n.status)})`;
  });
  const links = path.steps.map((s) => `${edgeParts(s).join(", ")}, ${s.records} records, weight ${fmtWeight(s.weight)}`);
  let out = names[0];
  for (let k = 0; k < links.length; k += 1) out += ` is connected to ${names[k + 1]} by ${links[k]};`;
  return `Evidence path: ${out.replace(/;$/, ".")}`;
}

function truncate(s, max) {
  return s.length > max ? `${s.slice(0, max - 1)}…` : s;
}

/**
 * Fixed layered layout: seed first, selected node last. Horizontal when every segment
 * has at least 170px for its node label, vertical otherwise. Two nodes use the full width.
 * Edge facts sit above the line and node facts below it, so they cannot collide.
 *
 * opts (all optional; the defaults are the Research view's):
 *   role(d, n)   label for a node's place in the path
 *   status(d)    status wording under a node
 *   belief       false hides the belief line
 *   top(step)    lines for what the link is made of
 *   facts(step)  further lines for the link (records, weight, dates)
 */
export function drawPath(svgEl, model, testbed, path, opts = {}) {
  const DOT = "  ·  ";
  const width = Math.max(280, Math.floor(svgEl.getBoundingClientRect().width || svgEl.parentNode.clientWidth));
  const svg = d3.select(svgEl);
  svg.selectAll("*").remove();
  const n = path.path.length;
  const nodes = path.path.map((id, k) => ({ ...nodeInfo(model, id), belief: path.path_beliefs[k], k }));
  const topOf = opts.top || edgeParts;
  const factsOf = opts.facts || ((s) => {
    const f = [`${fmtInt(s.records)} record${s.records === 1 ? "" : "s"}${DOT}weight ${fmtWeight(s.weight)}`];
    if (stepDates(s)) f.push(stepDates(s));
    return f;
  });
  const statusOf = opts.status || ((d) => statusLabel(testbed, d.status));
  const showBelief = opts.belief !== false;
  const role = opts.role ? (d) => opts.role(d, n) : (d) => (d.k === 0 ? "nearest seed" : (d.k === n - 1 ? "selected node" : "via"));
  const steps = path.steps.map((s) => ({ ...s, parts: topOf(s), facts: factsOf(s) }));
  const R = 10;

  const glyph = (g, d) => {
    const sk = statusKey(d.status);
    if (sk === "seed") g.append("rect").attr("x", -R).attr("y", -R).attr("width", 2 * R).attr("height", 2 * R).attr("class", "g-seed");
    else g.append("circle").attr("r", sk === "held" ? R : R - 1).attr("class", sk === "held" ? "g-held" : "g-none");
  };

  if (width >= 520 && (width - 2 * R - 8) / (n - 1) >= 170) {
    const seg = (width - 2 * R - 8) / (n - 1);
    // What the link is made of goes on one line when the segment is long enough.
    const oneLine = (s) => s.parts.join(DOT).length * 7 < seg - 48;
    const laid = steps.map((s) => ({ top: oneLine(s) ? [s.parts.join(DOT)] : s.parts, facts: s.facts }));
    const above = Math.max(...laid.map((l) => l.top.length + l.facts.length));
    const y = 14 + above * 17 + 8;
    const height = y + R + (showBelief ? 80 : 62);
    svg.attr("viewBox", `0 0 ${width} ${height}`).attr("height", height);
    const x = (k) => R + 4 + k * seg;

    const e = svg.selectAll("g.edge").data(steps).join("g").attr("class", "edge");
    e.append("line").attr("class", "d-edge").attr("x1", (d, k) => x(k) + R + 6).attr("x2", (d, k) => x(k + 1) - R - 6).attr("y1", y).attr("y2", y);
    e.each(function (d, k) {
      const g = d3.select(this);
      const mid = (x(k) + x(k + 1)) / 2;
      const lines = [...laid[k].top.map((text) => ({ text, cls: null })), ...laid[k].facts.map((text) => ({ text, cls: "d-num" }))];
      lines.forEach((ln, q) => {
        g.append("text").attr("class", ln.cls).attr("x", mid).attr("y", y - 12 - (lines.length - 1 - q) * 17).attr("text-anchor", "middle").text(ln.text);
      });
    });

    const g = svg.selectAll("g.node").data(nodes).join("g").attr("class", "node").attr("transform", (d) => `translate(${x(d.k)},${y})`);
    g.each(function (d) { glyph(d3.select(this), d); });
    const anchor = (d) => (d.k === 0 ? "start" : (d.k === n - 1 ? "end" : "middle"));
    const lx = (d) => (d.k === 0 ? -R : (d.k === n - 1 ? R : 0));
    const maxChars = Math.max(14, Math.floor((n === 2 ? seg * 0.48 : seg * 0.9) / 7.9));
    g.append("text").attr("class", "d-role").attr("x", lx).attr("y", R + 18).attr("text-anchor", anchor).text(role);
    g.append("text").attr("class", "d-id").attr("x", lx).attr("y", R + 36).attr("text-anchor", anchor).text((d) => truncate(nodeName(d), maxChars))
      .append("title").text((d) => nodeName(d));
    g.append("text").attr("class", (d) => `d-sub d-${statusKey(d.status)}`).attr("x", lx).attr("y", R + 54).attr("text-anchor", anchor).text(statusOf);
    if (showBelief) g.append("text").attr("class", "d-num").attr("x", lx).attr("y", R + 71).attr("text-anchor", anchor).text((d) => `belief ${fmtBelief(d.belief)}`);
  } else {
    // Vertical: nodes down the left edge, labels to the right.
    const nodeH = 50;
    const gaps = steps.map((s) => Math.max(40, 14 + (s.parts.length + (s.facts.length ? 1 : 0)) * 17));
    const ys = [18];
    for (let k = 0; k < gaps.length; k += 1) ys.push(ys[k] + nodeH + gaps[k]);
    const height = ys[n - 1] + nodeH;
    svg.attr("viewBox", `0 0 ${width} ${height}`).attr("height", height);
    const cx = R + 4;
    const tx = cx + R + 14;
    const maxChars = Math.max(14, Math.floor((width - tx) / 7.8));

    const e = svg.selectAll("g.edge").data(steps).join("g").attr("class", "edge");
    e.append("line").attr("class", "d-edge").attr("x1", cx).attr("x2", cx).attr("y1", (d, k) => ys[k] + R + 6).attr("y2", (d, k) => ys[k + 1] - R - 6);
    e.each(function (d, k) {
      const g = d3.select(this);
      const top = ys[k] + nodeH - 2;
      d.parts.forEach((t, j) => g.append("text").attr("x", tx).attr("y", top + j * 17).text(t));
      if (d.facts.length) g.append("text").attr("class", "d-num").attr("x", tx).attr("y", top + d.parts.length * 17).text(d.facts.join(DOT));
    });

    const g = svg.selectAll("g.node").data(nodes).join("g").attr("class", "node").attr("transform", (d) => `translate(${cx},${ys[d.k]})`);
    g.each(function (d) { glyph(d3.select(this), d); });
    const dx = tx - cx;
    g.append("text").attr("class", "d-role").attr("x", dx).attr("y", -6).text(role);
    g.append("text").attr("class", "d-id").attr("x", dx).attr("y", 11).text((d) => truncate(nodeName(d), maxChars));
    g.append("text").attr("class", (d) => `d-sub d-${statusKey(d.status)}`).attr("x", dx).attr("y", 28)
      .text((d) => (showBelief ? `${statusOf(d)}${DOT}belief ${fmtBelief(d.belief)}` : statusOf(d)));
  }
}

/** Links between this node and the other exported path nodes, excluding the path's own steps. */
function otherLinksHtml(model, testbed, row, path) {
  if (!model.subNodes.has(row.node)) return "";
  const onPath = new Set();
  if (path) for (const s of path.steps) onPath.add(`${Math.min(s.from, s.to)}-${Math.max(s.from, s.to)}`);
  const links = [];
  for (const e of model.subEdges) {
    if (e.source !== row.node && e.target !== row.node) continue;
    if (onPath.has(`${Math.min(e.source, e.target)}-${Math.max(e.source, e.target)}`)) continue;
    links.push({ e, other: nodeInfo(model, e.source === row.node ? e.target : e.source) });
  }
  if (!links.length) return "";
  links.sort((a, b) => b.e.weight - a.e.weight);
  const kindHead = links[0].e.channels ? "Channels" : "Relationship types";
  let rowsHtml = "";
  for (const { e, other } of links) {
    const sk = statusKey(other.status);
    rowsHtml += `<tr><td class="nowrap"><span class="mono"><span class="glyph glyph--${sk}"></span>${esc(nodeName(other))}</span>`
      + `<span class="cell-sub status--${sk}">${esc(statusLabel(testbed, other.status))}</span></td>`
      + `<td>${edgeParts(e).map((s) => `<span class="nowrap">${esc(s)}</span>`).join(", ")}</td>`
      + `<td class="num">${fmtInt(e.records)}</td><td class="num">${fmtWeight(e.weight)}</td></tr>`;
  }
  const others = model.subNodes.size - 1;
  return `<div class="section"><span class="label">Other links among exported path nodes</span>`
    + `<div class="table-scroll"><table class="data"><thead><tr><th>Node</th><th class="wrap">${kindHead}</th><th class="num">Records</th><th class="num">Weight</th></tr></thead>`
    + `<tbody>${rowsHtml}</tbody></table></div>`
    + `<p class="caption">Links between this node and the other ${others} nodes that appear on an exported path. This is not the node's full neighbourhood; the export carries edges among path nodes only.</p></div>`;
}

function methodTableHtml(ctx, row) {
  const { model, method, scope, n, noun } = ctx;
  const group = (title, list) => {
    if (!list.length) return "";
    let h = `<tr class="group"><th colspan="3">${title}</th></tr>`;
    for (const m of list) {
      const rk = rankText(row, m.name, scope);
      h += `<tr class="${m.name === method.name ? "is-selected" : ""}">`
        + `<td><span class="mono">${esc(m.name)}</span> <span class="d-gloss">${esc(methodGloss(m.name))}</span></td>`
        + `<td class="num">${fmtScore(m, row.scores[m.name])}</td>`
        + `<td class="num">${rk.html}</td></tr>`;
    }
    return h;
  };
  const partial = `<p class="caption">Each rank is among all ${fmtInt(n)} ${esc(noun)} of the working graph. A range is a tied score.</p>`;
  return `<div class="section"><span class="label">This node under each method</span>`
    + `<div class="table-scroll"><table class="data"><thead><tr><th>Method</th><th class="num">Score</th><th class="num">Rank</th></tr></thead><tbody>`
    + group("LBP variants", model.methods.filter((m) => m.isLbp))
    + group("Baselines", model.methods.filter((m) => !m.isLbp))
    + `</tbody></table></div>${partial}</div>`;
}
