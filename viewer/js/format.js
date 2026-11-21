// Number and id formatting. Every number on screen goes through here.

const INT = new Intl.NumberFormat("en-US");

export function fmtInt(n) {
  return INT.format(n);
}

const COUNT_METHODS = new Set(["two_hop_count", "degree"]);

/** A score under a method. LBP beliefs need five decimals: on the dense graph they differ in the fourth. */
export function fmtScore(method, value) {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  if (COUNT_METHODS.has(method.name)) return INT.format(Math.round(value));
  const v = Object.is(value, -0) ? 0 : value;
  return v.toFixed(method.isLbp ? 5 : 3);
}

export function fmtBelief(b) {
  return b.toFixed(4);
}

export function fmtWeight(w) {
  if (w === 0) return "0";
  return Math.abs(w) < 0.01 ? w.toFixed(5) : w.toFixed(3);
}

export function fmtCost(c) {
  return c.toFixed(3);
}

export function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
