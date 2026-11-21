// Check that every "Why it is here" sentence agrees with the two numeric columns beside it.
//
// Usage: node scripts/check_analyst_sentences.mjs
//
// It imports the viewer's own sentence code (viewer/js/plain.js), so it tests what the page
// shows, not a second copy of the wording. For every queue row of every file in viewer/data/
// (the non-seed rows that are candidates in the Analyst view's scope) it builds the sentence
// and reads the numbers back out of it:
//   - a row with direct links: the first number is the "linked" column, and the number of
//     records in the sentence is the "records" column. On ICIJ a sentence that gives no
//     separate record count must have link counts that sum to the records column, and its
//     link counts must be the row's counts by relationship type;
//   - a row with no direct link: both columns are 0 and the sentence's number is the
//     two-link count in the file.
// Run by scripts/validate_viewer.py. Node is used only for this check (the viewer itself has
// no build step); it needs Node 22.7 or later, which reads the ES modules without a package.json.
// Exits 1 on any disagreement.

import { readFileSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";
import path from "node:path";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const viewer = path.join(root, "viewer");
const { whySentence } = await import(pathToFileURL(path.join(viewer, "js", "plain.js")).href);
const content = JSON.parse(readFileSync(path.join(viewer, "content", "analyst.json"), "utf8"));
const index = JSON.parse(readFileSync(path.join(viewer, "data", "index.json"), "utf8")).files;

const numbers = (s) => (s.match(/\d[\d,]*/g) || []).map((x) => Number(x.replace(/,/g, "")));
const errors = [];
const summary = [];

for (const entry of index) {
  const d = JSON.parse(readFileSync(path.join(viewer, "data", entry.file), "utf8"));
  const tb = d.testbed;
  const words = content[tb].words;
  const scope = "person" in d.n_candidates ? "person" : Object.keys(d.n_candidates)[0];
  let rows = 0;
  let both = 0;
  let none = 0;
  for (const r of d.ranked) {
    if (!r.ranks[d.method][scope]) continue; // not in the queue
    rows += 1;
    const s = r.seed_links;
    const text = whySentence(tb, r, words);
    const nums = numbers(text);
    const fail = (why) => errors.push(`${entry.file} node ${r.node}: ${why}. Sentence: "${text}" Columns: ${s.n_seeds_direct} linked, ${s.records} records.`);
    if (s.n_seeds_direct === 0) {
      none += 1;
      if (s.records !== 0) fail("no direct link but the records column is not 0");
      if (!/^No direct link/.test(text)) fail("no direct link but the sentence does not say so");
      if (s.n_seeds_two_hop > 0 && !(nums.length === 1 && nums[0] === s.n_seeds_two_hop)) fail("the two-link count in the sentence is not the file's");
      continue;
    }
    if (nums[0] !== s.n_seeds_direct) fail("the first number is not the linked column");
    const m = text.match(/(\d[\d,]*) records?\b/);
    const stated = m ? Number(m[1].replace(/,/g, "")) : null;
    if (tb === "icij") {
      const linkCounts = stated === null ? nums.slice(1) : nums.slice(1, -1);
      const expect = Object.values(s.rel_types);
      if (linkCounts.length !== expect.length || linkCounts.some((v, k) => v !== expect[k])) fail("the link counts are not the row's counts by relationship type");
      const links = expect.reduce((a, b) => a + b, 0);
      if (stated === null) {
        if (links !== s.records) fail("the sentence gives links only, and they do not equal the records column");
      } else {
        both += 1;
        if (stated !== s.records) fail("the records in the sentence are not the records column");
        if (links === s.records) fail("the sentence repeats a record count equal to its link count");
      }
    } else if (stated !== s.records) {
      fail("the records in the sentence are not the records column");
    }
  }
  summary.push(`${entry.file}: ${rows} queue rows, ${none} with no direct link` + (tb === "icij" ? `, ${both} that state links and records separately` : ""));
}

for (const e of errors.slice(0, 20)) console.log(`FAIL ${e}`);
for (const s of summary) console.log(s);
console.log(`check_analyst_sentences: ${errors.length} disagreement(s)`);
process.exit(errors.length ? 1 : 0);
