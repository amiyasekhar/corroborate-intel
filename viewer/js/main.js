// State, wiring and the URL hash. One testbed is loaded at a time; switching replaces every panel.

import { loadIndex, loadContent, loadTestbed, viewRows, retention } from "./model.js";
import { RankedList, stripAxisHtml } from "./list.js";
import { renderEvidence, redrawPath } from "./evidence.js";
import { renderConvergence, renderMethods } from "./panels.js";
import { TESTBEDS, statusLabel, methodGloss, candidateNoun } from "./labels.js";
import { fmtInt, esc } from "./format.js";

const $ = (id) => document.getElementById(id);
const el = {
  testbeds: $("testbeds"), context: $("context"), standing: $("standing"), listMeta: $("list-meta"), method: $("method"),
  scopeField: $("scope-field"), scope: $("scope"), status: $("status"), q: $("q"), retention: $("retention"),
  axis: $("strip-axis"), list: $("list"), spacer: $("list-spacer"), foot: $("listfoot"),
  evidenceBody: $("evidence-body"), evidenceMeta: $("evidence-meta"), back: $("back"), masthead: $("masthead"),
  convBody: $("convergence-body"), convMeta: $("convergence-meta"), methodsBody: $("methods-body"), methodsMeta: $("methods-meta"),
};

const state = { testbed: null, method: null, scope: "all", status: "candidates", q: "", node: null };
let index = [];
let content = null;
let model = null;
let items = [];
let redrawConvergence = null;
const narrow = window.matchMedia("(max-width: 1023px)");
const phone = window.matchMedia("(max-width: 639px)");
const tight = window.matchMedia("(min-width: 1024px) and (max-width: 1279px)");

/** Rows take two lines on phones, and for ICIJ on a narrow two-column bench: its status labels are long. */
function applyRowMode() {
  const two = phone.matches || (state.testbed === "icij" && tight.matches);
  const root = document.documentElement;
  root.dataset.testbed = state.testbed || "";
  if (root.dataset.rows === (two ? "2" : "1")) return;
  root.dataset.rows = two ? "2" : "1";
  if (model) { list.measure(); renderList(); list.setSelected(list.selected, false); }
}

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
  if (model.scopes.length > 1) p.set("scope", state.scope);
  if (state.status !== "candidates") p.set("show", state.status);
  if (state.node !== null) p.set("node", String(state.node));
  history.replaceState(null, "", `#${p.toString()}`);
}

// ------------------------------------------------------------------ rendering

function ctx() {
  return {
    model, method: model.methodByName.get(state.method), scope: state.scope, testbed: state.testbed,
    n: model.raw.n_candidates[state.scope], noun: candidateNoun(state.testbed, state.scope),
  };
}

function renderTestbeds() {
  el.testbeds.innerHTML = index.map((f) => {
    const t = TESTBEDS[f.id] || { label: f.id };
    return `<button type="button" data-testbed="${esc(f.id)}" aria-pressed="${f.id === state.testbed}">${esc(t.label)}</button>`;
  }).join("");
}

function renderContext() {
  const g = model.raw.graph;
  const t = TESTBEDS[state.testbed] || { label: state.testbed, kind: "", standing: "" };
  const seeds = g.n_seed_entities !== undefined
    ? `${fmtInt(g.n_seed_entities)} seed entities<span class="wide"> (${fmtInt(g.n_seed_nodes_in_graph)} nodes)</span>`
    : `${fmtInt(g.n_seeds)} seeds`;
  el.context.innerHTML = `<b>${esc(t.label)}</b>, ${esc(t.kind)}<span class="wide"> &middot; test draw ${model.raw.draw}</span>`
    + ` &middot; ${seeds} &middot; working graph of ${fmtInt(g.n_nodes)} nodes<span class="wide">, ${fmtInt(g.n_edges)} edges</span>`;
  el.standing.textContent = t.standing || "";
}

function renderControls() {
  const opt = (m) => `<option value="${esc(m.name)}"${m.name === state.method ? " selected" : ""}>${esc(m.name)}${methodGloss(m.name) ? `: ${esc(methodGloss(m.name))}` : ""}</option>`;
  el.method.innerHTML = `<optgroup label="LBP variants">${model.methods.filter((m) => m.isLbp).map(opt).join("")}</optgroup>`
    + `<optgroup label="Baselines">${model.methods.filter((m) => !m.isLbp).map(opt).join("")}</optgroup>`;

  const scoped = model.scopes.length > 1;
  el.scopeField.hidden = !scoped;
  if (scoped) {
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
  const c = ctx();
  items = viewRows(model, state);
  list.setItems(items, c);
  el.axis.innerHTML = stripAxisHtml(c.n);

  // "1,961 of 14,948 candidate persons exported": the pool is the working graph, not the file.
  const exported = model.exported[state.scope];
  const pool = exported === c.n
    ? `${fmtInt(c.n)} ${c.noun}`
    : `${fmtInt(exported)} of ${fmtInt(c.n)} ${c.noun} exported`;
  const filtered = state.status !== "candidates" || state.q.trim() !== "";
  el.listMeta.textContent = filtered ? `${fmtInt(items.length)} shown · ${pool}` : pool;

  const ret = retention(model, state.scope);
  let line = "";
  if (ret && ret.kind === "entity") {
    line = `<b>${fmtInt(ret.inGraph)} of ${fmtInt(ret.total)}</b> held-out entities are in the working graph (within two hops of a seed). The other ${fmtInt(ret.total - ret.inGraph)} cannot be ranked by any method here.`;
  } else if (ret) {
    line = `<b>${fmtInt(ret.inGraph)} of ${fmtInt(ret.total)}</b> ${ret.kind === "person" ? "held-out persons" : "held-out positives"} are in the working graph. The cap removed the other <b>${fmtInt(ret.dropped)}</b>, which cannot be ranked.`;
  }
  if (exported !== c.n && state.method !== model.fileMethod) {
    line += ` Rows are the top exported under <span class="mono">${esc(model.fileMethod)}</span> plus every labelled node, so a node ranked high under <span class="mono">${esc(state.method)}</span> may be absent.`;
  }
  el.retention.innerHTML = line;
  el.retention.hidden = line === "";

  el.foot.innerHTML = `<span class="key"><span class="strip"><i class="m-sel" style="left:50%"></i></span>selected method</span>`
    + `<span class="key"><span class="strip"><i class="m-lbp" style="left:50%"></i></span>LBP variant</span>`
    + `<span class="key"><span class="strip"><i class="m-base" style="left:50%"></i></span>baseline</span>`
    + `<span>Rank among all ${fmtInt(c.n)} ${esc(c.noun)}, log scale, rank 1 at the left. A range such as <span class="mono">2&ndash;3</span> is a tied score, drawn at its middle.</span>`;
}

function renderEvidencePanel() {
  const row = state.node !== null ? model.rowByNode.get(state.node) : null;
  renderEvidence(el.evidenceBody, el.evidenceMeta, ctx(), row || null);
  el.evidenceBody.scrollTop = 0;
}

function renderSections() {
  redrawConvergence = renderConvergence(el.convBody, el.convMeta, model, state.method);
  if (content) renderMethods(el.methodsBody, el.methodsMeta, model, content, state.method, retention(model, state.scope));
  else el.methodsBody.innerHTML = `<p class="state">The method notes could not be loaded (content/methods.json).</p>`;
}

function renderAll(reveal) {
  renderControls();
  renderList();
  const row = state.node !== null ? model.rowByNode.get(state.node) : null;
  list.setSelected(row ? row.i : null, reveal);
  renderEvidencePanel();
  renderSections();
  writeHash();
  // The retention line can change the list's height; reveal the selection once layout has settled.
  if (reveal && row) requestAnimationFrame(() => list.setSelected(row.i, true));
}

// ------------------------------------------------------------------ actions

function select(row, how) {
  state.node = row.node;
  list.setSelected(row.i, how === "keyboard");
  renderEvidencePanel();
  writeHash();
  if (narrow.matches && how === "pointer") {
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

function clearPanels(message) {
  el.context.textContent = "";
  el.standing.textContent = "";
  el.listMeta.textContent = "";
  el.retention.hidden = true;
  el.spacer.style.height = "auto";
  el.spacer.innerHTML = message;
  for (const b of [el.evidenceBody, el.convBody, el.methodsBody]) b.innerHTML = "";
  for (const m of [el.evidenceMeta, el.convMeta, el.methodsMeta]) m.textContent = "";
}

async function showTestbed(id, wanted = {}) {
  const entry = index.find((f) => f.id === id);
  const t = TESTBEDS[id] || { label: id };
  state.testbed = id;
  renderTestbeds();
  model = null;
  applyRowMode();
  // Every panel is emptied before the other testbed loads: the two are never on screen together.
  clearPanels(`<p class="empty">Loading the ${esc(t.label)} export.</p>`);
  try {
    model = await loadTestbed(entry);
  } catch (err) {
    showError(err);
    return;
  }
  state.method = model.methodByName.has(wanted.method) ? wanted.method : model.fileMethod;
  state.scope = model.scopes.includes(wanted.scope) ? wanted.scope : (model.scopes.includes("person") ? "person" : model.scopes[0]);
  state.status = ["candidates", "held", "unlabelled", "seed"].includes(wanted.status) ? wanted.status : "candidates";
  state.q = "";
  el.list.scrollTop = 0;
  renderContext();
  renderControls();
  renderList();
  const node = wanted.node !== null && wanted.node !== undefined ? Number(wanted.node) : NaN;
  state.node = model.rowByNode.has(node) ? node : defaultNode();
  renderAll(true);
}

function showError(err) {
  clearPanels(`<p class="state">The data could not be loaded (${esc(err.message)}). From the repository root run `
    + `<code>python scripts/sync_viewer_data.py</code>, then serve this folder with <code>python -m http.server</code>.</p>`);
}

// ------------------------------------------------------------------ wiring

el.testbeds.addEventListener("click", (e) => {
  const b = e.target.closest("button[data-testbed]");
  if (b && b.dataset.testbed !== state.testbed) showTestbed(b.dataset.testbed);
});
el.method.addEventListener("change", () => { state.method = el.method.value; renderAll(true); });
el.scope.addEventListener("click", (e) => {
  const b = e.target.closest("button[data-scope]");
  if (!b || b.dataset.scope === state.scope) return;
  state.scope = b.dataset.scope;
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
narrow.addEventListener("change", () => { document.body.classList.remove("sheet-open"); });
phone.addEventListener("change", applyRowMode);
tight.addEventListener("change", applyRowMode);

// The bench fills the viewport below the masthead.
new ResizeObserver(() => {
  document.documentElement.style.setProperty("--chrome-h", `${el.masthead.offsetHeight}px`);
}).observe(el.masthead);

// Redraw SVG when a panel changes width (the path turns vertical when narrow; charts refit).
let lastW = 0;
new ResizeObserver((entries) => {
  const w = Math.round(entries[0].contentRect.width);
  if (!model || w === lastW) return;
  lastW = w;
  const row = state.node !== null ? model.rowByNode.get(state.node) : null;
  redrawPath(el.evidenceBody, ctx(), row);
}).observe(el.evidenceBody);
let lastC = 0;
new ResizeObserver((entries) => {
  const w = Math.round(entries[0].contentRect.width);
  if (!model || w === lastC || !redrawConvergence) return;
  lastC = w;
  redrawConvergence();
}).observe(el.convBody);

(async function start() {
  try {
    index = await loadIndex();
  } catch (err) {
    showError(err);
    return;
  }
  try {
    content = await loadContent();
  } catch (err) {
    content = null; // the methods panel says so; the rest of the page still works
  }
  const h = readHash();
  const known = (id) => index.some((f) => f.id === id);
  await showTestbed(known(h.testbed) ? h.testbed : index[0].id, h);
})();
