// Virtualised ranked list and rank strip. Only rows in view exist in the DOM,
// so a 2,000-row export scrolls at frame rate.

import { fmtInt, fmtScore, esc } from "./format.js";
import { statusLabel, statusKey, typeLabel } from "./labels.js";

const OVERSCAN = 8;

export class RankedList {
  /**
   * opts.rowHtml(row, k, list): markup for one row, for a list that is not the research table.
   * opts.rowVar: the CSS custom property that holds this list's row height.
   */
  constructor(listEl, spacerEl, onSelect, opts = {}) {
    this.el = listEl;
    this.spacer = spacerEl;
    this.onSelect = onSelect;
    this.customRow = opts.rowHtml || null;
    this.rowVar = opts.rowVar || "--row-h";
    this.rowSel = opts.rowSelector || ".row";
    this.idPrefix = opts.idPrefix || "row";
    this.items = [];
    this.ctx = null;
    this.selected = null; // row index in the model
    this.rowH = 34;
    this.frame = 0;

    this.keepInView = false;
    this.el.addEventListener("scroll", () => this.schedule(), { passive: true });
    // Once the reader scrolls the list themselves, stop pulling the selection back into view.
    for (const ev of ["wheel", "touchmove"]) this.el.addEventListener(ev, () => { this.keepInView = false; }, { passive: true });
    this.el.addEventListener("click", (e) => {
      const row = e.target.closest(this.rowSel);
      if (row) this.onSelect(this.ctx.model.rows[Number(row.dataset.i)], "pointer");
    });
    this.el.addEventListener("keydown", (e) => this.onKey(e));
    // When the list changes height (a line above it wraps, the window resizes), keep the selection in view.
    new ResizeObserver(() => { this.measure(); this.reveal(); this.render(); }).observe(this.el);
  }

  measure() {
    const h = parseFloat(getComputedStyle(document.documentElement).getPropertyValue(this.rowVar));
    if (h > 0) this.rowH = h;
  }

  /** ctx: { model, method, scope, n, testbed } */
  setItems(items, ctx) {
    this.items = items;
    this.ctx = ctx;
    this.pos = new Map(items.map((r, k) => [r.i, k]));
    this.measure();
    this.spacer.style.height = `${items.length * this.rowH}px`;
    this.render();
  }

  setSelected(rowIndex, reveal) {
    this.selected = rowIndex;
    this.keepInView = Boolean(reveal) || this.keepInView;
    if (reveal) this.reveal();
    this.el.setAttribute("aria-activedescendant", rowIndex === null ? "" : `${this.idPrefix}-${rowIndex}`);
    this.render();
  }

  /** Scroll the least amount that brings the selected row fully into view. */
  reveal() {
    if (!this.keepInView || !this.pos || !this.pos.has(this.selected)) return;
    const top = this.pos.get(this.selected) * this.rowH;
    const view = this.el.clientHeight;
    if (top < this.el.scrollTop) this.el.scrollTop = top;
    else if (top + this.rowH > this.el.scrollTop + view) this.el.scrollTop = top + this.rowH - view;
  }

  schedule() {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => { this.frame = 0; this.render(); });
  }

  render() {
    if (!this.ctx) return;
    const n = this.items.length;
    if (n === 0) {
      this.spacer.style.height = "auto";
      this.spacer.innerHTML = `<p class="empty">No rows match. <button class="linkish" type="button" data-clear>Clear the filter</button></p>`;
      return;
    }
    this.spacer.style.height = `${n * this.rowH}px`;
    const first = Math.max(0, Math.floor(this.el.scrollTop / this.rowH) - OVERSCAN);
    const last = Math.min(n, Math.ceil((this.el.scrollTop + this.el.clientHeight) / this.rowH) + OVERSCAN);
    let html = "";
    for (let k = first; k < last; k += 1) html += this.rowHtml(this.items[k], k);
    this.spacer.innerHTML = html;
  }

  rowHtml(r, k) {
    if (this.customRow) return this.customRow(r, k, this);
    const { model, method, scope, testbed } = this.ctx;
    const sk = statusKey(r.status);
    const hasPath = model.pathByTarget.has(r.node);
    const rankCell = rankText(r, method.name, scope);
    const primary = r.name ? esc(r.name) : String(r.node);
    const secondary = r.name ? `${typeLabel(r.type)} ${r.node}` : typeLabel(r.type);
    const nodeCls = r.name ? "row__node row__node--name" : "row__node mono";
    return `<div class="row cols" role="option" id="row-${r.i}" data-i="${r.i}" data-path="${hasPath ? 1 : 0}"`
      + ` aria-selected="${r.i === this.selected}" aria-posinset="${k + 1}" aria-setsize="${this.items.length}"`
      + ` style="transform:translateY(${k * this.rowH}px)">`
      + `<span class="row__rank mono num">${rankCell.html}</span>`
      + `<span class="${nodeCls}" title="${r.name ? esc(r.name) : ""}">${primary} <span class="type">${esc(secondary)}</span></span>`
      + `<span class="row__status status--${sk}"><span class="glyph glyph--${sk}"></span>${esc(statusLabel(testbed, r.status))}</span>`
      + `<span class="row__score mono num">${fmtScore(method, r.scores[method.name])}</span>`
      + stripHtml(this.ctx, r)
      + `<span class="row__path">${hasPath ? '<span class="pathmark" title="Evidence path exported"><span></span></span>' : ""}</span>`
      + `</div>`;
  }

  onKey(e) {
    const n = this.items.length;
    if (!n) return;
    const cur = this.pos.has(this.selected) ? this.pos.get(this.selected) : -1;
    const page = Math.max(1, Math.floor(this.el.clientHeight / this.rowH) - 1);
    let next = null;
    if (e.key === "ArrowDown") next = Math.min(n - 1, cur + 1);
    else if (e.key === "ArrowUp") next = Math.max(0, cur - 1);
    else if (e.key === "PageDown") next = Math.min(n - 1, cur + page);
    else if (e.key === "PageUp") next = Math.max(0, cur - page);
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = n - 1;
    else if (e.key === "Enter" && cur >= 0) { this.onSelect(this.items[cur], "pointer"); e.preventDefault(); return; }
    if (next === null) return;
    e.preventDefault();
    this.onSelect(this.items[next], "keyboard");
  }
}

/** True rank of a row under a method in a scope, as display text. A tied block shows its range. */
export function rankText(row, methodName, scope) {
  const r = row.ranks[methodName][scope];
  if (!r) return { html: '<i title="Not a candidate in this scope">&ndash;</i>', text: "not ranked in this scope", tied: false };
  const [lo, hi] = r;
  if (hi === lo) return { html: fmtInt(lo), text: fmtInt(lo), tied: false };
  const tip = `Tied score: ranks ${fmtInt(lo)} to ${fmtInt(hi)} share it`;
  return { html: `<span title="${tip}">${fmtInt(lo)}<i>&ndash;</i>${fmtInt(hi)}</span>`, text: `${fmtInt(lo)} to ${fmtInt(hi)} (tied)`, tied: true };
}

/** Position on the log-scale strip, 0 to 100. */
function stripX(rank, n) {
  if (n <= 1) return 0;
  return Math.min(100, (Math.log(rank) / Math.log(n)) * 100);
}

function stripHtml(ctx, r) {
  const { model, method, scope, n } = ctx;
  if (!r.ranks[method.name][scope]) return `<span class="row__strip"></span>`;
  let marks = "";
  const parts = [];
  for (const m of model.methods) {
    const [lo, hi] = r.ranks[m.name][scope];
    const x = stripX((lo + hi) / 2, n).toFixed(2);
    const cls = m.name === method.name ? "m-sel" : (m.isLbp ? "m-lbp" : "m-base");
    marks += `<i class="${cls}" style="left:${x}%"></i>`;
    parts.push(`${m.name} ${hi === lo ? lo : `${lo} to ${hi}`}`);
  }
  const label = `Rank under each method: ${parts.join(", ")}`;
  return `<span class="row__strip strip" role="img" aria-label="${esc(label)}" title="${esc(label)}">${marks}</span>`;
}

/** Axis ticks for the strip header: 1, 10, 100, 1k on the same log scale. */
export function stripAxisHtml(n) {
  let html = `<em class="label"><span class="long">Rank under every method</span><span class="short">All methods</span></em><b></b>`;
  for (let t = 1; t <= n; t *= 10) {
    const text = t >= 1000 ? `${t / 1000}k` : String(t);
    html += `<span style="left:${stripX(t, n).toFixed(2)}%">${text}</span>`;
  }
  return html;
}
