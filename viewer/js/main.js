// State, wiring and the URL hash. One testbed is loaded at a time; switching replaces every panel.

import { loadIndex, loadTestbed, computeRanks, viewRows } from "./model.js";
import { RankedList, stripAxisHtml } from "./list.js";
import { renderEvidence, redrawPath } from "./evidence.js";
import { TESTBEDS, statusLabel, methodGloss } from "./labels.js";
import { fmtInt, esc } from "./format.js";

const $ = (id) => document.getElementById(id);
const el = {
  testbeds: $("testbeds"), context: $("context"), listMeta: $("list-meta"), method: $("method"),
  scopeField: $("scope-field"), scope: $("scope"), status: $("status"), q: $("q"), notice: $("notice"),
  axis: $("strip-axis"), list: $("list"), spacer: $("list-spacer"), foot: $("listfoot"),
  evidenceBody: $("evidence-body"), evidenceMeta: $("evidence-meta"), back: $("back"), masthead: $("masthead"),
};

const state = { testbed: null, method: null, scope: "all", status: "candidates", q: "", node: null };
let index = [];
let model = null;
let ranks = null;
let items = [];
const mobile = window.matchMedia("(max-width: 1023px)");

const list = new RankedList(el.list, el.spacer, (row, how) => select(row, how));

// ------------------------------------------------------------------ hash

function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  return { testbed: p.get("testbed"), method: p.get("method"), scope: p.get("scope"), status: p.get("show"), node: p.get("node") };
}

function writeHash() {
  const p = new URLSearchParams();
  p.set("testbed", state.testbed);
  p.set("method", state.method);
  if (el.scopeField.hidden === false) p.set("scope", state.scope);
  if (state.status !== "candidates") p.set("show", state.status);
  if (state.node !== null) p.set("node", String(state.node));
  history.replaceState(null, "", `#${p.toString()}`);
}

// ------------------------------------------------------------------ rendering

function ctx() {
  return { model, ranks, method: model.methodByName.get(state.method), testbed: state.testbed };
}

function renderTestbeds() {
  el.testbeds.innerHTML = index.map((f) => {
    const t = TESTBEDS[f.id] || { label: f.id, enabled: true };
    return `<button type="button" data-testbed="${esc(f.id)}" aria-pressed="${f.id === state.testbed}"${t.enabled ? "" : " disabled"}>`
      + `${esc(t.label)}${t.enabled ? "" : " <small>(not built yet)</small>"}</button>`;
  }).join("");
}

function renderContext() {
  const g = model.raw.graph;
  const t = TESTBEDS[state.testbed] || { label: state.testbed, kind: "" };
  const seeds = g.n_seeds ?? g.n_seed_nodes_in_graph ?? model.rows.filter((r) => r.status === "seed").length;
  el.context.innerHTML = `<b>${esc(t.label)}</b>, ${esc(t.kind)}<span class="wide"> &middot; test draw ${model.raw.draw}</span>`
    + ` &middot; ${fmtInt(seeds)} seeds &middot; working graph of ${fmtInt(g.n_nodes)} nodes<span class="wide">, ${fmtInt(g.n_edges)} edges</span>`;
}

function renderControls() {
  const opt = (m) => `<option value="${esc(m.name)}"${m.name === state.method ? " selected" : ""}>${esc(m.name)}${methodGloss(m.name) ? `: ${esc(methodGloss(m.name))}` : ""}</option>`;
  el.method.innerHTML = `<optgroup label="LBP variants">${model.methods.filter((m) => m.isLbp).map(opt).join("")}</optgroup>`
    + `<optgroup label="Baselines">${model.methods.filter((m) => !m.isLbp).map(opt).join("")}</optgroup>`;

  const hasPersons = model.types.includes("person") && model.types.length > 1;
  el.scopeField.hidden = !hasPersons;
  if (hasPersons) {
    el.scope.innerHTML = `<button type="button" data-scope="person" aria-pressed="${state.scope === "person"}">Persons</button>`
      + `<button type="button" data-scope="all" aria-pressed="${state.scope === "all"}">All types</button>`;
  }
  const s = (v, label) => `<option value="${v}"${state.status === v ? " selected" : ""}>${esc(label)}</option>`;
  el.status.innerHTML = s("candidates", "Candidates")
    + s("held", `Only ${statusLabel(state.testbed, "held-out positive")}`)
    + s("unlabelled", `Only ${statusLabel(state.testbed, "unlabelled")}`)
    + s("seed", "Seeds (not ranked)");
  el.q.value = state.q;
}

function renderList() {
  items = viewRows(model, ranks, state);
  const c = ctx();
  list.setItems(items, c);
  el.axis.innerHTML = stripAxisHtml(ranks.n);
  const what = state.status === "seed" ? "seeds" : (state.status === "candidates" && !state.q ? "candidates" : `of ${fmtInt(ranks.n)} candidates`);
  el.listMeta.textContent = `${fmtInt(items.length)} ${what}`;

  const partialOther = !model.complete && state.method !== model.fileMethod;
  el.notice.hidden = !partialOther;
  if (partialOther) {
    el.notice.innerHTML = `Ranks under <span class="mono">${esc(state.method)}</span> are positions within the ${fmtInt(model.rows.length)} exported rows `
      + `(the top ${fmtInt(model.cut)} under <span class="mono">${esc(model.fileMethod)}</span> plus every labelled node), not within the ${fmtInt(model.raw.graph.n_nodes)}-node working graph.`;
  }
  el.foot.innerHTML = `<span class="key"><span class="strip"><i class="m-sel" style="left:50%"></i></span>selected method</span>`
    + `<span class="key"><span class="strip"><i class="m-lbp" style="left:50%"></i></span>LBP variant</span>`
    + `<span class="key"><span class="strip"><i class="m-base" style="left:50%"></i></span>baseline</span>`
    + `<span>Log scale, rank 1 at the left. A range such as <span class="mono">2&ndash;3</span> is a tied score, drawn at its middle.</span>`;
}

function renderEvidencePanel() {
  const row = state.node !== null ? model.rowByNode.get(state.node) : null;
  const c = ctx();
  renderEvidence(el.evidenceBody, el.evidenceMeta, c, row || null);
  el.evidenceBody.scrollTop = 0;
}

function renderAll(reveal) {
  renderControls();
  renderList();
  const row = state.node !== null ? model.rowByNode.get(state.node) : null;
  list.setSelected(row ? row.i : null, reveal);
  renderEvidencePanel();
  writeHash();
}

// ------------------------------------------------------------------ actions

function select(row, how) {
  state.node = row.node;
  list.setSelected(row.i, how === "keyboard");
  renderEvidencePanel();
  writeHash();
  if (mobile.matches && how === "pointer") {
    document.body.classList.add("sheet-open");
    el.back.focus();
  }
}

function closeSheet() {
  document.body.classList.remove("sheet-open");
  el.list.focus();
}

function defaultNode() {
  const withPath = items.find((r) => model.pathByTarget.has(r.node));
  return (withPath || items[0] || { node: null }).node;
}

async function showTestbed(id, wanted = {}) {
  const entry = index.find((f) => f.id === id);
  const t = TESTBEDS[id] || { label: id };
  state.testbed = id;
  renderTestbeds();
  model = null;
  el.context.textContent = "";
  el.spacer.innerHTML = `<p class="empty">Loading the ${esc(t.label)} export.</p>`;
  el.evidenceBody.innerHTML = "";
  try {
    model = await loadTestbed(entry);
  } catch (err) {
    showError(err);
    return;
  }
  state.method = model.methodByName.has(wanted.method) ? wanted.method : model.fileMethod;
  const hasPersons = model.types.includes("person") && model.types.length > 1;
  state.scope = hasPersons ? (wanted.scope === "all" ? "all" : "person") : "all";
  state.status = ["candidates", "held", "unlabelled", "seed"].includes(wanted.status) ? wanted.status : "candidates";
  state.q = "";
  ranks = computeRanks(model, state.scope);
  renderContext();
  renderControls();
  renderList();
  const node = wanted.node !== null && wanted.node !== undefined ? Number(wanted.node) : NaN;
  state.node = model.rowByNode.has(node) ? node : defaultNode();
  renderAll(true);
}

function showError(err) {
  el.spacer.innerHTML = `<p class="state">The data could not be loaded (${esc(err.message)}). From the repository root run `
    + `<code>python scripts/sync_viewer_data.py</code>, then serve this folder with <code>python -m http.server</code>.</p>`;
  el.evidenceBody.innerHTML = "";
  el.listMeta.textContent = "";
}

// ------------------------------------------------------------------ wiring

el.testbeds.addEventListener("click", (e) => {
  const b = e.target.closest("button[data-testbed]");
  if (b && !b.disabled && b.dataset.testbed !== state.testbed) showTestbed(b.dataset.testbed);
});
el.method.addEventListener("change", () => { state.method = el.method.value; renderAll(true); });
el.scope.addEventListener("click", (e) => {
  const b = e.target.closest("button[data-scope]");
  if (!b || b.dataset.scope === state.scope) return;
  state.scope = b.dataset.scope;
  ranks = computeRanks(model, state.scope);
  renderAll(true);
});
el.status.addEventListener("change", () => { state.status = el.status.value; renderAll(true); });
el.q.addEventListener("input", () => { state.q = el.q.value; renderList(); list.setSelected(list.selected, false); });
el.spacer.addEventListener("click", (e) => {
  if (!e.target.closest("[data-clear]")) return;
  state.q = ""; state.status = "candidates";
  renderAll(true);
});
el.back.addEventListener("click", closeSheet);
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && document.body.classList.contains("sheet-open")) closeSheet(); });
mobile.addEventListener("change", () => { document.body.classList.remove("sheet-open"); });

// The bench fills the viewport below the masthead.
new ResizeObserver(() => {
  document.documentElement.style.setProperty("--chrome-h", `${el.masthead.offsetHeight}px`);
}).observe(el.masthead);

// Redraw the path when the evidence panel changes width (the layout turns vertical when narrow).
let lastW = 0;
new ResizeObserver((entries) => {
  const w = Math.round(entries[0].contentRect.width);
  if (!model || w === lastW) return;
  lastW = w;
  const row = state.node !== null ? model.rowByNode.get(state.node) : null;
  redrawPath(el.evidenceBody, ctx(), row);
}).observe(el.evidenceBody);

(async function start() {
  try {
    index = await loadIndex();
  } catch (err) {
    showError(err);
    return;
  }
  const h = readHash();
  const enabled = (id) => index.some((f) => f.id === id) && (TESTBEDS[id] ? TESTBEDS[id].enabled : true);
  const first = index.find((f) => enabled(f.id));
  await showTestbed(enabled(h.testbed) ? h.testbed : first.id, h);
})();
