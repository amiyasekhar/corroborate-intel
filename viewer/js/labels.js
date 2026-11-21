// Labels for testbeds, statuses, node types and methods.
// Wording follows CLAUDE.md: a label describes list membership or split role, nothing more.

export const TESTBEDS = {
  vast2020: {
    label: "VAST 2020 MC1",
    kind: "synthetic graph",
    plain: "synthetic test data",
    standing: "Synthetic data with planted groups. A held-out positive is a planted-group node that was not used as a seed.",
  },
  icij: {
    label: "ICIJ Offshore Leaks",
    kind: "real records",
    plain: "real leaked records",
    standing: "A sanctions listing is list membership and nothing more. A node that is not on the list is shown by its node type and id, never by name.",
  },
};

// The export stores the same three status strings for both testbeds.
const STATUS = {
  vast2020: {
    seed: "seed",
    "held-out positive": "held-out positive",
    unlabelled: "unlabelled",
  },
  icij: {
    seed: "seed, on sanctions list",
    "held-out positive": "on sanctions list, held out",
    unlabelled: "not on list",
    "not on list": "not on list",
  },
};

export function statusLabel(testbed, status) {
  return (STATUS[testbed] && STATUS[testbed][status]) || status;
}

/** seed | held | none: selects glyph shape and colour. */
export function statusKey(status) {
  if (status === "seed") return "seed";
  if (status === "held-out positive") return "held";
  return "none";
}

/** What a candidate is called in a scope: the denominator's noun. */
export function candidateNoun(testbed, scope) {
  if (scope === "person") return "candidate persons";
  return testbed === "icij" ? "candidate nodes" : "candidates of any type";
}

export function typeLabel(type) {
  return String(type).replace(/_/g, " ");
}

// One short gloss per method, shown beside its code name. The code names match the report.
const METHOD_GLOSS = {
  lbp_channel_multi: "raw channel weights",
  lbp_reltype: "raw relationship-type weights",
  lbp_uniform: "uniform weights",
  lbp_norm: "degree-normalised",
  lbp_evidence_k: "evidence threshold",
  lbp_evidence_norm: "evidence threshold, normalised",
  lbp_evidence_expand: "evidence threshold, expanded graph",
  lbp_pseudoneg_channel_multi: "raw, pseudo-negatives",
  lbp_pseudoneg_norm: "normalised, pseudo-negatives",
  shortest_path: "negative path cost from nearest seed",
  max_direct_edge: "strongest direct seed link",
  sum_direct_edges: "sum of direct seed links",
  two_hop_count: "seeds within two hops",
  degree: "number of neighbours",
};

export function methodGloss(name) {
  return METHOD_GLOSS[name] || "";
}
