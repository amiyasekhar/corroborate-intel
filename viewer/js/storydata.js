// The facts the story tells, computed from the viewer file. No DOM and no drawing here, so
// scripts/check_story.mjs can run the same code the page runs.
//
// Where each value comes from:
//   picks           story_subgraph.picks: the first 25 candidates under the file's method, in
//                   the experiment's rank order (persons on VAST, non-seed nodes on ICIJ)
//   hits            picks whose status is "held-out positive". On ICIJ they are counted in
//                   distinct listed entities (`entity`), the unit of the paper's P@25
//   seeds           graph.n_seeds (VAST) or graph.n_seed_entities (ICIJ)
//   total, inside   hidden positives in all and in the working graph: graph.heldout_person_total
//                   and heldout_person_in_graph (VAST); n_heldout_entities and
//                   graph.retained_in_working_graph (ICIJ)
//   linked          picks with at least one direct link to the starting set (seed_links)
//   a, b            chosen by rule, never by id: the first pick that is a hidden positive, and
//                   the highest-placed pick that is not in the answer key
//   n               n_candidates[scope]: everyone the system ranked
// Numbers from the report (averages over the test runs, the size of the full dataset) are not
// computed here; they come from content/analyst.json and content/story.json with their sources.

/** Direct links of a row, one per member of the starting set. On ICIJ the seed nodes of one
 *  listed entity are merged, so the unit is the entity, as in the queue's columns. */
export function directLinks(testbed, row) {
  const links = row.direct_links || [];
  if (testbed !== "icij") {
    return links.map((l) => ({ id: l.seed, name: null, label: `known member ${l.seed}`, records: l.records, channels: l.channels }));
  }
  const by = new Map();
  for (const l of links) {
    const key = l.entity || `node-${l.seed}`;
    let g = by.get(key);
    if (!g) { g = { id: l.seed, name: null, label: null, records: 0, rel_types: [] }; by.set(key, g); }
    g.records += l.records;
    g.rel_types.push(...l.rel_types);
    if (!g.name && l.seed_name) g.name = l.seed_name; // a seed is on the sanctions list: its name may be shown
    if (!g.label) g.label = l.seed_display || `list entry ${l.seed}`;
  }
  const out = [...by.values()];
  for (const g of out) if (g.name) g.label = g.name;
  return out.sort((x, y) => y.records - x.records || x.id - y.id);
}

export function storyFacts(raw) {
  const st = raw.story_subgraph;
  if (!st || !Array.isArray(st.picks)) return null;
  const tb = raw.testbed;
  const g = raw.graph;
  const byNode = new Map(raw.ranked.map((r) => [r.node, r]));
  const picks = st.picks.map((id) => byNode.get(id)).filter(Boolean);
  if (picks.length !== st.picks.length) return null;

  const held = picks.filter((r) => r.status === "held-out positive");
  const hits = tb === "icij" ? new Set(held.map((r) => r.entity)).size : held.length;
  const total = tb === "icij" ? raw.n_heldout_entities : g.heldout_person_total;
  const inside = tb === "icij" ? g.retained_in_working_graph : g.heldout_person_in_graph;
  const linked = picks.filter((r) => r.seed_links && r.seed_links.n_seeds_direct > 0).length;
  const aIndex = picks.findIndex((r) => r.status === "held-out positive");
  const bIndex = picks.findIndex((r) => r.status === "unlabelled");

  // The map draws every pick, and each member of the starting set that links to a pick.
  const pickSet = new Set(st.picks);
  const seedNodes = st.nodes.filter((n) => n.status === "seed");
  const touching = new Set();
  for (const e of st.edges) {
    if (pickSet.has(e.source) && !pickSet.has(e.target)) touching.add(e.target);
    if (pickSet.has(e.target) && !pickSet.has(e.source)) touching.add(e.source);
  }
  const drawnSeeds = seedNodes.filter((n) => touching.has(n.node));

  return {
    testbed: tb, scope: st.scope, picks,
    n: raw.n_candidates[st.scope],
    seeds: g.n_seed_entities !== undefined ? g.n_seed_entities : g.n_seeds,
    seedNodes: seedNodes.length,
    hits, notHits: picks.length - held.length, heldPicks: held.length,
    total, inside, outside: total - inside, lower: inside - hits,
    linked,
    a: aIndex >= 0 ? { row: picks[aIndex], pos: aIndex + 1 } : null,
    b: bIndex >= 0 ? { row: picks[bIndex], pos: bIndex + 1 } : null,
    drawnSeeds, undrawn: seedNodes.length - drawnSeeds.length,
    looked: g.n_nodes,
  };
}

const INT = new Intl.NumberFormat("en-US");

/**
 * The numbers the story takes from content/analyst.json: averages over the test runs (report
 * tables), and three counts recomputed from results.json by scripts/validate_viewer.py: the
 * lowest and highest count over the test runs, and the simple rule's count on the run shown.
 */
export function storyNums(ac) {
  const n = ac.numbers;
  const v = (k) => (n[k] ? n[k].value : undefined);
  return { test_runs: v("test_runs"), p_model: v("p_at_25_model"), p_baseline: v("p_at_25_baseline"),
    hits_min: v("hits25_min"), hits_max: v("hits25_max"), baseline_this_run: v("baseline_hits25_this_run") };
}

/** Placeholder values for the sentences in content/story.json. `nums` comes from storyNums. */
export function storyVars(f, nums) {
  const hits25 = (p) => (p * 25).toFixed(1); // P@25 is a fraction of the first 25 entries
  return {
    seeds: INT.format(f.seeds), seed_nodes: INT.format(f.seedNodes), n: INT.format(f.n),
    hits: INT.format(f.hits), were: f.hits === 1 ? "was" : "were", are: f.hits === 1 ? "is" : "are",
    total: INT.format(f.total), inside: INT.format(f.inside), outside: INT.format(f.outside),
    lower: INT.format(f.lower), are_lower: f.lower === 1 ? "is" : "are",
    linked: INT.format(f.linked),
    b_pos: f.b ? String(f.b.pos) : "", a_pos: f.a ? String(f.a.pos) : "",
    drawn: INT.format(f.drawnSeeds.length), undrawn: INT.format(f.undrawn),
    test_runs: String(nums.test_runs), model_hits: hits25(nums.p_model), baseline_hits: hits25(nums.p_baseline),
    hits_min: nums.hits_min === undefined ? "" : String(nums.hits_min),
    hits_max: nums.hits_max === undefined ? "" : String(nums.hits_max),
    baseline_this_run: nums.baseline_this_run === undefined ? "" : String(nums.baseline_this_run),
  };
}

export function fillText(text, vars) {
  return text.replace(/\{(\w+)\}/g, (m, k) => (k in vars && vars[k] !== "" ? vars[k] : m));
}

/** The six headlines, in order. A headline whose numbers are missing comes back null. */
export function storyHeadlines(f, sections, vars) {
  return sections.map((s, i) => {
    let t = s.headline;
    if (i === 3 && f.linked === f.picks.length && s.headline_all) t = s.headline_all;
    const out = fillText(t, vars);
    return /\{\w+\}/.test(out) ? null : out;
  });
}
