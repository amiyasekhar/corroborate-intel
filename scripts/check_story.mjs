// Check the story at the top of the Analyst view against the files it is drawn from.
//
// Usage: node scripts/check_story.mjs
//
// It imports the viewer's own code (viewer/js/storydata.js), so it tests the headlines the
// page shows, not a second copy. For every file in viewer/data/ it checks that:
//   - all six headlines can be built (no number missing) and each is one sentence of at most
//     14 words;
//   - each section has at most two supporting sentences, each one sentence;
//   - the bottom line after section 6 has a kicker and two sentences with every number filled;
//   - the counts add up: hits + lower + outside = all hidden positives, and the hits are the
//     picks in the file whose status is "held-out positive";
//   - the two contrasted entries were chosen by rule: the first pick that is a hidden positive
//     and the highest-placed pick that is not in the answer key;
//   - every pick is in queue order: pick k sits inside the pick's own rank range in the file.
// Prints the six headlines per testbed. Run by scripts/validate_viewer.py. Exits 1 on failure.

import { readFileSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";
import path from "node:path";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const viewer = path.join(root, "viewer");
const { storyFacts, storyVars, storyNums, storyHeadlines, fillText } = await import(pathToFileURL(path.join(viewer, "js", "storydata.js")).href);
const story = JSON.parse(readFileSync(path.join(viewer, "content", "story.json"), "utf8"));
const analyst = JSON.parse(readFileSync(path.join(viewer, "content", "analyst.json"), "utf8"));
const index = JSON.parse(readFileSync(path.join(viewer, "data", "index.json"), "utf8")).files;

const errors = [];
const words = (s) => s.trim().split(/\s+/).length;
const sentences = (s) => (s.match(/[.?!](\s|$)/g) || []).length;

for (const entry of index) {
  const d = JSON.parse(readFileSync(path.join(viewer, "data", entry.file), "utf8"));
  const tb = d.testbed;
  const sc = story[tb];
  const ac = analyst[tb];
  if (!sc || !ac) { errors.push(`${tb}: no story text`); continue; }
  const f = storyFacts(d);
  if (!f) { errors.push(`${tb}: the file has no usable story_subgraph`); continue; }
  if (sc.sections.length !== 6) errors.push(`${tb}: the story must have six sections, has ${sc.sections.length}`);
  const vars = storyVars(f, storyNums(ac));
  const heads = storyHeadlines(f, sc.sections, vars);
  console.log(`${tb}:`);
  heads.forEach((h, i) => {
    if (!h) { errors.push(`${tb}: headline ${i + 1} cannot be built from the file`); return; }
    console.log(`  ${i + 1}. ${h}  [${words(h)} words]`);
    if (words(h) > 14) errors.push(`${tb}: headline ${i + 1} has ${words(h)} words, the limit is 14`);
    if (sentences(h) !== 1) errors.push(`${tb}: headline ${i + 1} is not one sentence`);
    const sup = sc.sections[i].support.map((t) => fillText(t, vars));
    if (sup.length > 2) errors.push(`${tb}: section ${i + 1} has ${sup.length} supporting sentences, the limit is 2`);
    sup.forEach((t, k) => {
      if (/\{\w+\}/.test(t)) errors.push(`${tb}: section ${i + 1} sentence ${k + 1} has a number missing: ${t}`);
      if (sentences(t) !== 1) errors.push(`${tb}: section ${i + 1} sentence ${k + 1} is not one sentence: ${t}`);
    });
  });
  const bl = sc.bottom_line;
  if (!bl || !bl.kicker || !Array.isArray(bl.sentences) || bl.sentences.length !== 2) errors.push(`${tb}: bottom_line needs a kicker and exactly two sentences`);
  else {
    console.log(`  bottom line:`);
    bl.sentences.map((t) => fillText(t, vars)).forEach((t, k) => {
      console.log(`    ${t}`);
      if (/\{\w+\}/.test(t)) errors.push(`${tb}: bottom line sentence ${k + 1} has a number missing: ${t}`);
      if (sentences(t) !== 1) errors.push(`${tb}: bottom line sentence ${k + 1} is not one sentence: ${t}`);
    });
  }
  if (f.picks.length !== 25) errors.push(`${tb}: ${f.picks.length} picks, expected 25`);
  if (f.hits + f.lower + f.outside !== f.total) errors.push(`${tb}: ${f.hits} + ${f.lower} + ${f.outside} is not ${f.total}`);
  if (f.lower < 0 || f.outside < 0) errors.push(`${tb}: a part of the missed bar is negative`);
  // The legend under the 25 marks counts marks; the headline counts hidden positives in the
  // paper's unit (entities on ICIJ). They must be the same number, or the wording needs a second unit.
  if (f.heldPicks !== f.hits) errors.push(`${tb}: ${f.heldPicks} picks are hidden positives but they are ${f.hits} distinct entities`);
  if (f.heldPicks + f.notHits !== f.picks.length) errors.push(`${tb}: picks by status do not add up`);
  if (f.a && (f.a.row.status !== "held-out positive" || f.picks.slice(0, f.a.pos - 1).some((r) => r.status === "held-out positive"))) errors.push(`${tb}: entry A is not the first hidden positive among the picks`);
  if (f.b && (f.b.row.status !== "unlabelled" || f.picks.slice(0, f.b.pos - 1).some((r) => r.status === "unlabelled"))) errors.push(`${tb}: entry B is not the highest-placed pick outside the answer key`);
  f.picks.forEach((r, k) => {
    const rk = r.ranks[d.method][f.scope];
    if (!rk || k + 1 < rk[0] || k + 1 > rk[1]) errors.push(`${tb}: pick ${k + 1} (node ${r.node}) has rank range ${JSON.stringify(rk)}`);
  });
}

for (const e of errors) console.log(`FAIL ${e}`);
console.log(`check_story: ${index.length} file(s), ${errors.length} failure(s)`);
process.exit(errors.length ? 1 : 0);
