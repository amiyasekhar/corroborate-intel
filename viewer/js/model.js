// Load an export and derive what the views need. The export format is fixed
// (docs/notes.md sections 4b and 5); nothing here writes to it.
//
// Ranks come from the file: each ranked row carries `ranks[method][scope] = [lo, hi]`,
// the range of its tied block among ALL candidates of the working graph in that scope
// (null where the row is not a candidate), and `n_candidates[scope]` is the pool size.
// The viewer never ranks the exported rows against each other.

const TOP_KEYS = ["testbed", "draw", "method", "config", "graph", "ranked", "path_subgraph", "residuals", "n_candidates"];

export async function loadIndex() {
  const res = await fetch("data/index.json", { cache: "no-cache" });
  if (!res.ok) throw new Error(`data/index.json: HTTP ${res.status}`);
  return (await res.json()).files;
}

export async function loadContent() {
  const res = await fetch("content/methods.json", { cache: "no-cache" });
  if (!res.ok) throw new Error(`content/methods.json: HTTP ${res.status}`);
  return res.json();
}

export async function loadAnalystContent() {
  const res = await fetch("content/analyst.json", { cache: "no-cache" });
  if (!res.ok) throw new Error(`content/analyst.json: HTTP ${res.status}`);
  return res.json();
}

export async function loadStoryContent() {
  const res = await fetch("content/story.json", { cache: "no-cache" });
  if (!res.ok) throw new Error(`content/story.json: HTTP ${res.status}`);
  return res.json();
}

export async function loadTestbed(entry) {
  const res = await fetch(`data/${entry.file}`, { cache: "no-cache" });
  if (!res.ok) throw new Error(`data/${entry.file}: HTTP ${res.status}`);
  const raw = await res.json();
  const missing = TOP_KEYS.filter((k) => !(k in raw));
  if (missing.length) throw new Error(`data/${entry.file}: missing keys ${missing.join(", ")}`);
  if (!raw.ranked.length || !raw.ranked[0].ranks) throw new Error(`data/${entry.file}: ranked rows carry no true ranks`);
  return buildModel(raw);
}

function buildModel(raw) {
  const rows = raw.ranked;
  rows.forEach((r, i) => { r.i = i; });

  // Methods in the file's own order; kind comes from the embedded config when present.
  const kinds = new Map((raw.config.methods || []).map((m) => [m.name, m.kind]));
  const methods = Object.keys(rows[0].scores).map((name) => ({
    name,
    isLbp: kinds.has(name) ? kinds.get(name) === "lbp" : name in raw.residuals,
  }));
  const methodByName = new Map(methods.map((m) => [m.name, m]));

  const scopes = Object.keys(raw.n_candidates); // "person" and "all" on VAST, "all" on ICIJ
  const sub = raw.path_subgraph;
  const exported = {};
  for (const s of scopes) exported[s] = rows.reduce((k, r) => k + (r.ranks[raw.method][s] ? 1 : 0), 0);

  return {
    raw, rows, methods, methodByName, scopes, exported,
    fileMethod: raw.method, testbed: raw.testbed,
    subNodes: new Map(sub.nodes.map((n) => [n.node, n])),
    subEdges: sub.edges,
    pathByTarget: new Map(sub.paths.map((p) => [p.target, p])),
    rowByNode: new Map(rows.map((r) => [r.node, r])),
  };
}

/** [lo, hi] for a row under a method in a scope, or null when it is not a candidate there. */
export function rankOf(row, methodName, scope) {
  return row.ranks[methodName][scope];
}

/** Rows to list, in display order: by true rank under the selected method, then file order. */
export function viewRows(model, state) {
  const name = state.method;
  const scope = state.scope;
  const q = state.q.trim().toLowerCase();
  const out = [];
  for (const r of model.rows) {
    if (state.status === "seed") {
      if (r.status !== "seed") continue;
    } else {
      if (!r.ranks[name][scope]) continue;
      if (state.status === "held" && r.status !== "held-out positive") continue;
      if (state.status === "unlabelled" && r.status !== "unlabelled") continue;
    }
    if (q && !String(r.node).includes(q) && !(r.name && r.name.toLowerCase().includes(q))) continue;
    out.push(r);
  }
  if (state.status === "seed") out.sort((a, b) => b.scores[name] - a.scores[name] || a.i - b.i);
  else out.sort((a, b) => a.ranks[name][scope][0] - b.ranks[name][scope][0] || a.i - b.i);
  return out;
}

/** Held-out retention for the scope on screen, from the graph summary. null when the file has no figures. */
export function retention(model, scope) {
  const g = model.raw.graph;
  if (model.testbed === "icij") {
    if (g.retained_in_working_graph === undefined || model.raw.n_heldout_entities === undefined) return null;
    return { kind: "entity", inGraph: g.retained_in_working_graph, total: model.raw.n_heldout_entities };
  }
  if (scope === "person" && g.heldout_person_total !== undefined) {
    return { kind: "person", inGraph: g.heldout_person_in_graph, total: g.heldout_person_total, dropped: g.heldout_person_dropped };
  }
  if (g.heldout_all_total !== undefined) {
    return { kind: "node", inGraph: g.heldout_all_in_graph, total: g.heldout_all_total, dropped: g.heldout_all_total - g.heldout_all_in_graph };
  }
  return null;
}
