// Plain-language wording for the Analyst view. No method names, scores or weights here.
// Every sentence is built from counts in the viewer file; nothing is inferred.

import { fmtInt } from "./format.js";
import { typeLabel } from "./labels.js";

// One record of a channel, in words. The channel names are the export's (VAST 2020).
const CHANNEL_NOUN = {
  phone: ["phone call", "phone calls"],
  email: ["email", "emails"],
  sell: ["sale record", "sale records"],
  buy: ["purchase record", "purchase records"],
  author_of: ["authorship record", "authorship records"],
  financial: ["financial record", "financial records"],
  travel_to: ["travel record", "travel records"],
};
const CHANNEL_BY = { phone: "phone", email: "email", sell: "sales", buy: "purchases", author_of: "authorship", financial: "financial records", travel_to: "travel" };

// One link of a relationship type, in words (ICIJ). The collapsed edge keeps no direction,
// so the wording says what kind of link joins two records, not which one is the officer.
const REL_NOUN = {
  officer_of: ["officer link", "officer links"],
  intermediary_of: ["intermediary link", "intermediary links"],
  connected_to: ["“connected to” link", "“connected to” links"],
  underlying: ["underlying-holder link", "underlying-holder links"],
};

function plural(n, pair) {
  return `${fmtInt(n)} ${n === 1 ? pair[0] : pair[1]}`;
}

export function joinAnd(parts) {
  if (parts.length <= 1) return parts.join("");
  if (parts.length === 2) return `${parts[0]} and ${parts[1]}`;
  return `${parts.slice(0, -1).join(", ")} and ${parts[parts.length - 1]}`;
}

// Channels are always named in the export's own order, whatever order a row's links were read in.
const CHANNEL_ORDER = Object.keys(CHANNEL_NOUN);
function ordered(channels) {
  return Object.entries(channels).sort((a, b) => {
    const ia = CHANNEL_ORDER.indexOf(a[0]);
    const ib = CHANNEL_ORDER.indexOf(b[0]);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || a[0].localeCompare(b[0]);
  });
}

/** {phone: 12, email: 9} -> ["12 phone calls", "9 emails"] */
export function channelCounts(channels) {
  return ordered(channels).map(([k, v]) => plural(v, CHANNEL_NOUN[k] || [`${typeLabel(k)} record`, `${typeLabel(k)} records`]));
}

/** ["officer_of"] or {officer_of: 2} -> ["2 officer links"] */
export function relCounts(relTypes) {
  const counts = Array.isArray(relTypes)
    ? relTypes.reduce((m, t) => { m[t] = (m[t] || 0) + 1; return m; }, {})
    : relTypes;
  return Object.entries(counts).map(([k, v]) => plural(v, REL_NOUN[k] || [`${typeLabel(k)} link`, `${typeLabel(k)} links`]));
}

/** What one link is made of, as a list of written-out counts. */
export function linkCounts(link) {
  if (link.channels) return channelCounts(link.channels);
  if (link.rel_types) return relCounts(link.rel_types);
  return [];
}

/** "Person 649553", or the name where the file carries one (privacy rule). */
export function entryLabel(node) {
  if (node.name) return node.name;
  const t = typeLabel(node.type);
  return `${t.charAt(0).toUpperCase()}${t.slice(1)} ${node.node}`;
}

export function entryLabelLower(node) {
  return node.name ? node.name : `${typeLabel(node.type)} ${node.node}`;
}

/** The "Why it is here" sentence, from the row's direct links to the starting set. */
export function whySentence(testbed, row, words) {
  const s = row.seed_links;
  if (!s) return "";
  const n = s.n_seeds_direct;
  if (n === 0) {
    const k = s.n_seeds_two_hop;
    if (k === null || k === undefined) return "No direct link.";
    if (k === 0) return `No direct link, and none within two links.`;
    // The unit of the two-link count is whatever the file carries: known members on VAST,
    // list entries (seed nodes, not entities) on ICIJ. The wording names it; it is never mixed.
    return `No direct link; within two links of ${plural(k, [words.two_link_one, words.two_link_many])}.`;
  }
  if (testbed === "icij") {
    // The columns beside this sentence show entities linked and link records. The sentence
    // counts links; when the records behind them are a different number it says both, so the
    // sentence and the Records column never disagree (scripts/check_analyst_sentences.mjs).
    const links = Object.values(s.rel_types).reduce((a, b) => a + b, 0);
    const records = s.records === links ? "" : `, ${plural(s.records, ["record", "records"])}`;
    return `Directly linked to ${plural(n, [words.seed_one, words.seed_many])}: ${joinAnd(relCounts(s.rel_types))}${records}.`;
  }
  const by = joinAnd(ordered(s.channels).map(([c]) => CHANNEL_BY[c] || typeLabel(c)));
  return `Direct contact with ${plural(n, [words.seed_one, words.seed_many])}: ${plural(s.records, ["record", "records"])} by ${by}.`;
}

/** Years on a link's records, where the file has them (ICIJ). */
export function linkDates(link) {
  const years = [...new Set((link.start_dates || []).filter(Boolean).map((d) => String(d).slice(-4)))];
  return years.length ? `dated ${years.join(", ")}` : "";
}
