// Full-width sections under the bench: convergence, and methods and caveats.

import { fmtInt, esc } from "./format.js";
import { methodGloss } from "./labels.js";

const d3 = window.d3;

function fmtSci(v) {
  if (v === 0) return "0";
  const [m, e] = v.toExponential(2).split("e");
  return `${m}e${Number(e)}`;
}

/**
 * Convergence: one small chart per LBP run in `residuals`, all on the same axes
 * (sweep on x, residual on a log y), so runs compare by eye. Small multiples were
 * chosen over one chart with eight lines: no legend, no colour coding, and each
 * run keeps its own label and facts.
 */
export function renderConvergence(el, metaEl, model, selectedMethod) {
  const res = model.raw.residuals;
  const names = Object.keys(res);
  const tol = model.raw.config.tol;
  const maxIter = model.raw.config.max_iter;
  const maxLen = Math.max(...names.map((n) => res[n].length));
  const all = names.flatMap((n) => res[n]).filter((v) => v > 0);
  const yMin = Math.min(tol / 3, d3.min(all));
  const yMax = d3.max(all);
  metaEl.textContent = `${names.length} LBP runs on draw ${model.raw.draw} · tolerance 1e${Math.round(Math.log10(tol))} · at most ${fmtInt(maxIter)} sweeps`;

  el.innerHTML = `<p class="prose section-lede">Largest change in any message per sweep, on a log scale. A run stops when the change falls below the tolerance (dashed). `
    + `Every chart shares the same axes. LBP has no convergence guarantee on a graph with cycles, and a residual can rise before it falls.</p>`
    + `<div class="multiples">${names.map((n) => {
      const r = res[n];
      const last = r[r.length - 1];
      const conv = last < tol;
      const mono = r.every((v, i) => i === 0 || v <= r[i - 1]);
      return `<figure class="multiple${n === selectedMethod ? " is-selected" : ""}">`
        + `<figcaption><span class="mono">${esc(n)}</span><span class="d-gloss">${esc(methodGloss(n))}</span></figcaption>`
        + `<svg class="chart" data-run="${esc(n)}" role="img" aria-label="${esc(`${n}: ${r.length} sweeps, final residual ${fmtSci(last)}, ${conv ? "converged" : "not converged"}`)}"></svg>`
        + `<p class="multiple__facts"><b class="mono">${fmtInt(r.length)}</b> sweeps &middot; final <span class="mono">${fmtSci(last)}</span> &middot; `
        + `${conv ? "converged" : `stopped at ${fmtInt(maxIter)} sweeps`}${mono ? "" : " &middot; not monotone"}</p>`
        + `</figure>`;
    }).join("")}</div>`;

  const draw = () => {
    el.querySelectorAll("svg.chart").forEach((svgEl) => {
      const r = res[svgEl.dataset.run];
      const w = Math.max(160, Math.floor(svgEl.getBoundingClientRect().width));
      const h = 112;
      const m = { l: 34, r: 8, t: 6, b: 18 };
      const x = d3.scaleLinear().domain([1, Math.max(2, maxLen)]).range([m.l, w - m.r]);
      const y = d3.scaleLog().domain([yMin, yMax]).range([h - m.b, m.t]).clamp(true);
      const svg = d3.select(svgEl).attr("viewBox", `0 0 ${w} ${h}`).attr("height", h);
      svg.selectAll("*").remove();
      const ticks = [];
      for (let e = Math.ceil(Math.log10(yMin)); e <= Math.floor(Math.log10(yMax)); e += 2) ticks.push(10 ** e);
      const g = svg.append("g");
      g.selectAll("line.grid").data(ticks).join("line").attr("class", "c-grid").attr("x1", m.l).attr("x2", w - m.r).attr("y1", (d) => y(d)).attr("y2", (d) => y(d));
      g.selectAll("text.yt").data(ticks).join("text").attr("class", "c-tick").attr("x", m.l - 5).attr("y", (d) => y(d) + 3.5).attr("text-anchor", "end").text((d) => `1e${Math.round(Math.log10(d))}`);
      svg.append("line").attr("class", "c-tol").attr("x1", m.l).attr("x2", w - m.r).attr("y1", y(tol)).attr("y2", y(tol));
      svg.append("line").attr("class", "c-axis").attr("x1", m.l).attr("x2", w - m.r).attr("y1", h - m.b).attr("y2", h - m.b);
      const xt = [1, maxLen];
      svg.selectAll("text.xt").data(xt).join("text").attr("class", "c-tick").attr("x", (d) => x(d)).attr("y", h - 5)
        .attr("text-anchor", (d, i) => (i === 0 ? "start" : "end")).text((d, i) => (i === 0 ? "sweep 1" : fmtInt(d)));
      const line = d3.line().x((d, i) => x(i + 1)).y((d) => y(Math.max(d, yMin)));
      svg.append("path").attr("class", "c-line").attr("d", line(r));
      svg.append("circle").attr("class", "c-end").attr("r", 2.5).attr("cx", x(r.length)).attr("cy", y(Math.max(r[r.length - 1], yMin)));
    });
  };
  draw();
  return draw;
}

function retentionSentence(ret) {
  if (!ret) return "";
  if (ret.kind === "entity") {
    return `On this draw ${fmtInt(ret.inGraph)} of the ${fmtInt(ret.total)} held-out entities are in the working graph, within two hops of a seed; no method on this page can rank the other ${fmtInt(ret.total - ret.inGraph)}.`;
  }
  const what = ret.kind === "person" ? "held-out persons" : "held-out positives of any node type";
  return `On this draw ${fmtInt(ret.inGraph)} of the ${fmtInt(ret.total)} ${what} are in the working graph; the cap removed the other ${fmtInt(ret.dropped)}, and no method on this page can rank them.`;
}

/** Methods and caveats, from content/methods.json. Only the loaded testbed's text is shown. */
export function renderMethods(el, metaEl, model, content, selectedMethod, ret) {
  const c = content[model.testbed];
  if (!c) {
    el.innerHTML = `<p class="state">No method notes are written for this testbed.</p>`;
    return;
  }
  metaEl.textContent = c.title;
  const item = (m) => `<div class="method${m.name === selectedMethod ? " is-selected" : ""}"><dt class="mono">${esc(m.name)}</dt>`
    + `<dd>${esc(c.methods[m.name] || "No note written for this method.")}</dd></div>`;
  el.innerHTML = `<div class="notes">`
    + `<div class="notes__prose">`
    + `<h3 class="label">What the paper found on this testbed</h3><p class="prose">${esc(c.summary)}</p><p class="prose">${esc(content.shared.mechanism)}</p>`
    + `<h3 class="label">Caveats</h3><p class="prose">${esc(content.shared.scores)}</p><p class="prose">${esc(c.caveats)}</p>`
    + (ret ? `<p class="prose">${esc(retentionSentence(ret))}</p>` : "")
    + `</div>`
    + `<div class="notes__methods">`
    + `<h3 class="label">LBP variants</h3><p class="prose prose--small">${esc(content.shared.lbp)}</p>`
    + `<dl class="methods">${model.methods.filter((m) => m.isLbp).map(item).join("")}</dl>`
    + `<h3 class="label">Baselines</h3>`
    + `<dl class="methods">${model.methods.filter((m) => !m.isLbp).map(item).join("")}</dl>`
    + `</div></div>`;
}
