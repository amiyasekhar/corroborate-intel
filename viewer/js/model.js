// Load an export and derive what the views need. The export format is fixed
// (docs/notes.md sections 4b and 5); nothing here writes to it.

const TOP_KEYS = ["testbed", "draw", "method", "config", "graph", "ranked", "path_subgraph", "residuals"];

export async function loadIndex() {
  const res = await fetch("data/index.json", { cache: "no-cache" });
  if (!res.ok) throw new Error(`data/index.json: HTTP ${res.status}`);
  return (await res.json()).files;
}

export async function loadTestbed(entry) {
  const res = await fetch(`data/${entry.file}`, { cache: "no-cache" });
  if (!res.ok) throw new Error(`data/${entry.file}: HTTP ${res.status}`);
  const raw = await res.json();
  const missing = TOP_KEYS.filter((k) => !(k in raw));
  if (missing.length) throw new Error(`data/${entry.file}: missing keys ${missing.join(", ")}`);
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

  // Is the export the whole working graph? If not, find where the complete block ends:
  // rows are written in descending score under the file's method, then labelled rows are appended.
  const complete = rows.length === raw.graph.n_nodes;
  let cut = rows.length;
  if (!complete) {
    cut = 1;
    while (cut < rows.length && rows[cut].scores[raw.method] <= rows[cut - 1].scores[raw.method]) cut += 1;
    // Appended rows are all labelled, and one can by chance continue the descending order.
    // Be conservative: end the complete block at its last unlabelled row.
    while (cut > 1 && rows[cut - 1].status !== "unlabelled") cut -= 1;
  }

  const sub = raw.path_subgraph;
  const subNodes = new Map(sub.nodes.map((n) => [n.node, n]));
  const pathByTarget = new Map(sub.paths.map((p) => [p.target, p]));
  const rowByNode = new Map(rows.map((r) => [r.node, r]));
  const types = [...new Set(rows.map((r) => r.type))];

  return {
    raw, rows, methods, methodByName, complete, cut,
    fileMethod: raw.method, testbed: raw.testbed,
    subNodes, subEdges: sub.edges, pathByTarget, rowByNode, types,
  };
}

/**
 * Rank every candidate in scope under every method.
 * Candidates are non-seed rows whose type is in scope. Rows with equal scores form a
 * tied block and carry its first and last rank; the paper breaks ties with a seeded
 * permutation the export does not carry, so the middle of the block is the expected rank.
 * Returns { n, inScope, rank[method], rankHi[method], beyond }.
 *   rank, rankHi: Int32Array by row index, first and last rank of the row's tied block
 *           (equal when the score is unique), 0 where the row is not a candidate.
 *   beyond: Uint8Array, 1 where the row sits below the complete block of a partial export,
 *           so its rank under the file's method is only known to be greater than `beyondAfter`.
 */
export function computeRanks(model, scopeType) {
  const { rows, methods } = model;
  const n = rows.length;
  const inScope = new Uint8Array(n);
  const cand = [];
  for (const r of rows) {
    if (r.status !== "seed" && (scopeType === "all" || r.type === scopeType)) {
      inScope[r.i] = 1;
      cand.push(r.i);
    }
  }
  const rank = {};
  const rankHi = {};
  for (const m of methods) {
    const name = m.name;
    const order = cand.slice().sort((a, b) => rows[b].scores[name] - rows[a].scores[name] || a - b);
    const lo = new Int32Array(n);
    const hi = new Int32Array(n);
    let k = 0;
    while (k < order.length) {
      let j = k;
      while (j + 1 < order.length && rows[order[j + 1]].scores[name] === rows[order[k]].scores[name]) j += 1;
      for (let q = k; q <= j; q += 1) { lo[order[q]] = k + 1; hi[order[q]] = j + 1; }
      k = j + 1;
    }
    rank[name] = lo;
    rankHi[name] = hi;
  }
  const beyond = new Uint8Array(n);
  let beyondAfter = cand.length;
  if (!model.complete) {
    beyondAfter = 0;
    for (const i of cand) {
      if (i < model.cut) beyondAfter += 1;
      else beyond[i] = 1;
    }
  }
  return { n: cand.length, inScope, rank, rankHi, beyond, beyondAfter, fileMethod: model.fileMethod };
}

/** Rows to list, in display order. */
export function viewRows(model, ranks, state) {
  const { rows } = model;
  const name = state.method;
  const q = state.q.trim().toLowerCase();
  const out = [];
  for (const r of rows) {
    if (state.status === "seed") {
      if (r.status !== "seed") continue;
    } else {
      if (!ranks.inScope[r.i]) continue;
      if (state.status === "held" && r.status !== "held-out positive") continue;
      if (state.status === "unlabelled" && r.status !== "unlabelled") continue;
    }
    if (q && !String(r.node).includes(q) && !(r.name && r.name.toLowerCase().includes(q))) continue;
    out.push(r);
  }
  if (state.status === "seed") {
    out.sort((a, b) => b.scores[name] - a.scores[name] || a.i - b.i);
  } else {
    const rk = ranks.rank[name];
    out.sort((a, b) => rk[a.i] - rk[b.i] || a.i - b.i);
  }
  return out;
}
