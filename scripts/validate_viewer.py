"""Validate the viewer data under viewer/data/.

Usage: python scripts/validate_viewer.py

Checks, for every file listed in viewer/data/index.json:
1. The copy matches its source export byte for byte (sha256), so the viewer
   never shows stale data.
2. The top-level keys are present (the original eight plus `n_candidates`),
   and ranked rows, path-subgraph nodes, edges and path records carry the
   fields the viewer reads.
3. True ranks: every ranked row has `ranks[method][scope]` for every method and
   every scope in `n_candidates`. A seed has null everywhere; a non-seed row has
   a range [lo, hi] with 1 <= lo <= hi <= n_candidates[scope] in the "all" scope
   (and in "person" exactly when it is a person). Under the file's own method
   the rows must be in non-decreasing rank order down to the export cut, and two
   rows with different scores must not share a range.
4. Direct links to seeds: every ranked row has `seed_links` (how many seeds it
   links to directly, records, counts by channel or relationship type, the
   strongest link, seeds within two hops). The counts must agree with each
   other, the strongest link must point at a seed row, and a row has a direct
   link exactly when its max_direct_edge score is positive.
5. Analyst view text (viewer/content/analyst.json): each P@25 it quotes equals
   the report table it names, to the table's three decimals; three orientation
   statements and at most eight glossary entries per testbed; the number of
   test runs equals the test draws in the file's config.
6. Analyst view sentences: scripts/check_analyst_sentences.mjs runs the viewer's
   own "Why it is here" code over every queue row and fails if the numbers in a
   sentence differ from the row's two numeric columns. It needs Node (22.7 or
   later); a missing Node is reported as a failure, not skipped.
7. Privacy rule (CLAUDE.md), ICIJ only: no node that is not on the sanctions
   list carries a name. In the export such a node has status "unlabelled" in
   `ranked` and `path_subgraph.nodes`, and "not on list" in a path record's
   `target_status`; both spellings are checked, in every name-bearing field.

Exits 1 on any failure, 0 otherwise.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import shutil
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "viewer" / "data"

TOP_KEYS = ["testbed", "draw", "method", "config", "graph", "ranked", "path_subgraph", "residuals", "n_candidates"]
RANKED_KEYS = ["rank", "node", "type", "status", "scores", "ranks", "seed_links"]
SUBGRAPH_KEYS = ["nodes", "edges", "paths"]
SUB_NODE_KEYS = ["node", "belief", "type", "status"]
SUB_EDGE_KEYS = ["source", "target", "weight", "records"]
PATH_KEYS = ["target", "belief", "nearest_seed", "cost", "path", "path_beliefs", "steps"]
STEP_KEYS = ["from", "to", "weight", "records"]
STATUSES = {"seed", "held-out positive", "unlabelled"}
UNLISTED = {"unlabelled", "not on list"}
ID_DISPLAY = re.compile(r"^[a-z_ ]+ \d+$")  # "officer 80000191": node type and id, no name


def missing(d: dict, keys: list[str]) -> list[str]:
    return [k for k in keys if k not in d]


def check_file(entry: dict, errors: list[str]) -> None:
    path = DATA / entry["file"]
    tag = entry["file"]
    if not path.exists():
        errors.append(f"{tag}: listed in index.json but missing")
        return
    raw = path.read_bytes()
    src = ROOT / entry["source"]
    if not src.exists():
        errors.append(f"{tag}: source {entry['source']} missing")
    elif hashlib.sha256(src.read_bytes()).hexdigest() != hashlib.sha256(raw).hexdigest():
        errors.append(f"{tag}: differs from {entry['source']}; run python scripts/sync_viewer_data.py")
    if hashlib.sha256(raw).hexdigest() != entry.get("sha256"):
        errors.append(f"{tag}: sha256 does not match index.json; run python scripts/sync_viewer_data.py")
    d = json.loads(raw)

    m = missing(d, TOP_KEYS)
    if m:
        errors.append(f"{tag}: missing top-level keys {m}")
        return
    if not isinstance(d["ranked"], list) or not d["ranked"]:
        errors.append(f"{tag}: ranked is empty or not a list")
        return
    methods = set(d["ranked"][0]["scores"]) if "scores" in d["ranked"][0] else set()
    if d["method"] not in methods:
        errors.append(f"{tag}: file method {d['method']!r} not among score keys")
    for i, r in enumerate(d["ranked"]):
        m = missing(r, RANKED_KEYS)
        if m:
            errors.append(f"{tag}: ranked[{i}] missing {m}"); break
        if r["status"] not in STATUSES:
            errors.append(f"{tag}: ranked[{i}] unknown status {r['status']!r}"); break
        if set(r["scores"]) != methods:
            errors.append(f"{tag}: ranked[{i}] score keys differ from ranked[0]"); break
    check_ranks(tag, d, methods, errors)
    check_seed_links(tag, d, errors)
    ps = d["path_subgraph"]
    m = missing(ps, SUBGRAPH_KEYS)
    if m:
        errors.append(f"{tag}: path_subgraph missing {m}")
        return
    for name, rows, keys in (("nodes", ps["nodes"], SUB_NODE_KEYS), ("edges", ps["edges"], SUB_EDGE_KEYS), ("paths", ps["paths"], PATH_KEYS)):
        for i, r in enumerate(rows):
            m = missing(r, keys)
            if m:
                errors.append(f"{tag}: path_subgraph.{name}[{i}] missing {m}"); break
    for i, p in enumerate(ps["paths"]):
        if len(p["path"]) != len(p["path_beliefs"]) or len(p["steps"]) != len(p["path"]) - 1:
            errors.append(f"{tag}: path_subgraph.paths[{i}] path, beliefs and steps disagree in length")
        for s in p["steps"]:
            m = missing(s, STEP_KEYS)
            if m:
                errors.append(f"{tag}: path_subgraph.paths[{i}] step missing {m}"); break
            if "channels" not in s and "rel_types" not in s:
                errors.append(f"{tag}: path_subgraph.paths[{i}] step has neither channels nor rel_types"); break
    if not isinstance(d["residuals"], dict) or not all(isinstance(v, list) and v for v in d["residuals"].values()):
        errors.append(f"{tag}: residuals must map each LBP method to a non-empty list")

    if d["testbed"] == "icij":
        check_privacy(tag, d, errors)


def check_ranks(tag: str, d: dict, methods: set, errors: list[str]) -> None:
    """True ranks are present, in range, and consistent with the scores."""
    nc = d["n_candidates"]
    if not isinstance(nc, dict) or "all" not in nc or not all(isinstance(v, int) and v > 0 for v in nc.values()):
        errors.append(f"{tag}: n_candidates must map each scope (at least 'all') to a positive integer")
        return
    scopes = set(nc)
    g = d["graph"]
    n_seeds = g.get("n_seeds", g.get("n_seed_nodes_in_graph"))
    if n_seeds is not None and nc["all"] != g["n_nodes"] - n_seeds:
        errors.append(f"{tag}: n_candidates['all'] = {nc['all']} but graph has {g['n_nodes']} nodes and {n_seeds} seeds")
    if "person" in nc and "n_persons" in g and nc["person"] != g["n_persons"] - g["n_seeds"]:
        errors.append(f"{tag}: n_candidates['person'] = {nc['person']} but graph has {g['n_persons']} persons and {g['n_seeds']} seeds")
    by_range: dict = {}
    for i, r in enumerate(d["ranked"]):
        rk = r["ranks"]
        if set(rk) != methods:
            errors.append(f"{tag}: ranked[{i}] ranks keys differ from score keys"); return
        for m in methods:
            if set(rk[m]) != scopes:
                errors.append(f"{tag}: ranked[{i}] ranks[{m}] scopes {sorted(rk[m])} differ from n_candidates {sorted(scopes)}"); return
            for sc in scopes:
                v = rk[m][sc]
                expect = r["status"] != "seed" and (sc == "all" or r["type"] == sc)
                if (v is not None) != expect:
                    errors.append(f"{tag}: ranked[{i}] node {r['node']} ranks[{m}][{sc}] should be {'a range' if expect else 'null'}"); return
                if v is None:
                    continue
                if not (isinstance(v, list) and len(v) == 2 and 1 <= v[0] <= v[1] <= nc[sc]):
                    errors.append(f"{tag}: ranked[{i}] node {r['node']} ranks[{m}][{sc}] = {v} is not a range within 1..{nc[sc]}"); return
                # equal ranges must mean equal scores, and a better score a strictly better range
                key = (m, sc, v[0])
                prev = by_range.setdefault(key, (v[1], r["scores"][m]))
                if prev != (v[1], r["scores"][m]):
                    errors.append(f"{tag}: ranks[{m}][{sc}] range starting at {v[0]} is shared by rows with different scores or ends"); return
    for m in methods:
        for sc in scopes:
            rows = sorted((r["ranks"][m][sc][0], -r["scores"][m]) for r in d["ranked"] if r["ranks"][m][sc] is not None)
            if any(a[0] < b[0] and a[1] > b[1] for a, b in zip(rows, rows[1:])):
                errors.append(f"{tag}: ranks[{m}][{sc}] are not in descending score order")
    if d["testbed"] == "icij" and not isinstance(d.get("n_heldout_entities"), int):
        errors.append(f"{tag}: n_heldout_entities missing (needed for the retention line)")


def check_seed_links(tag: str, d: dict, errors: list[str]) -> None:
    """The per-row summary of direct links to seeds is complete and self-consistent."""
    kind = "rel_types" if d["testbed"] == "icij" else "channels"
    seeds = {r["node"] for r in d["ranked"] if r["status"] == "seed"}
    for i, r in enumerate(d["ranked"]):
        s = r["seed_links"]
        where = f"{tag}: ranked[{i}] node {r['node']} seed_links"
        m = missing(s, ["n_seeds_direct", "records", kind, "strongest", "n_seeds_two_hop"])
        if m:
            errors.append(f"{where} missing {m}"); return
        n, rec, st = s["n_seeds_direct"], s["records"], s["strongest"]
        if n == 0:
            if rec != 0 or st is not None or s[kind]:
                errors.append(f"{where}: no direct link but records, strongest or {kind} are set"); return
        else:
            if rec < n or st is None or not s[kind]:
                errors.append(f"{where}: {n} direct links but records {rec}, strongest {st is not None}, {kind} {bool(s[kind])}"); return
            if st["seed"] not in seeds:
                errors.append(f"{where}: strongest link points at {st['seed']}, which is not a seed row"); return
            if not (1 <= st["records"] <= rec) or kind not in st or not st[kind]:
                errors.append(f"{where}: strongest link records or {kind} are inconsistent"); return
        if kind == "channels" and sum(s["channels"].values()) != rec:
            errors.append(f"{where}: channel counts sum to {sum(s['channels'].values())}, records is {rec}"); return
        if kind == "rel_types" and s.get("n_seed_nodes_direct", 0) < n:
            errors.append(f"{where}: fewer seed nodes than seed entities"); return
        if r["status"] != "seed" and "max_direct_edge" in r["scores"] and (n > 0) != (r["scores"]["max_direct_edge"] > 0):
            errors.append(f"{where}: n_seeds_direct = {n} disagrees with max_direct_edge = {r['scores']['max_direct_edge']}"); return
        if s["n_seeds_two_hop"] is not None and r["status"] != "seed" and s["n_seeds_two_hop"] < n:
            errors.append(f"{where}: fewer seeds within two hops than directly linked"); return
    for i, p in enumerate(d["path_subgraph"]["paths"]):
        row = next((r for r in d["ranked"] if r["node"] == p["target"]), None)
        if row and len(p["path"]) == 2 and row["seed_links"]["n_seeds_direct"] < 1:
            errors.append(f"{tag}: path {i} is one hop but its target has no direct seed link")


TABLE_FOR = {"vast2020": "vast_e1_test.tex", "icij": "icij_e1_test.tex"}


def table_p_at_25(table: pathlib.Path, method: str) -> float | None:
    """Mean P@25 of a method from a generated report table (second numeric column)."""
    key = "\\texttt{" + method.replace("_", "\\_") + "}"
    for line in table.read_text().splitlines():
        if line.strip().startswith(key + " &"):
            cells = [c.strip() for c in line.split("&")]
            m = re.search(r"[-+]?\d+\.\d+", cells[2])
            return float(m.group(0)) if m else None
    return None


def check_analyst_content(files: list[dict], errors: list[str]) -> None:
    path = ROOT / "viewer" / "content" / "analyst.json"
    tag = "content/analyst.json"
    if not path.exists():
        errors.append(f"{tag}: missing"); return
    c = json.loads(path.read_text())
    for entry in files:
        tb = entry["testbed"]
        if tb not in c:
            errors.append(f"{tag}: no text for testbed {tb}"); continue
        block = c[tb]
        if len(block.get("orientation", [])) != 3:
            errors.append(f"{tag}: {tb} must have exactly three orientation statements")
        if not 1 <= len(block.get("glossary", [])) <= 8:
            errors.append(f"{tag}: {tb} glossary must have 1 to 8 entries")
        nums = block.get("numbers", {})
        table = ROOT / "docs" / "report" / "tables" / TABLE_FOR[tb]
        for name in ("p_at_25_model", "p_at_25_baseline"):
            n = nums.get(name)
            if not n or "source" not in n or "method" not in n:
                errors.append(f"{tag}: {tb} numbers.{name} needs value, method and source"); continue
            got = table_p_at_25(table, n["method"]) if table.exists() else None
            if got is None:
                errors.append(f"{tag}: {tb} numbers.{name}: no P@25 for {n['method']} in {table.relative_to(ROOT)}")
            elif abs(got - n["value"]) > 1e-9:
                errors.append(f"{tag}: {tb} numbers.{name} = {n['value']} but {table.relative_to(ROOT)} has {got} for {n['method']}")
        d = json.loads((DATA / entry["file"]).read_text())
        if nums.get("p_at_25_model", {}).get("method") != d["method"]:
            errors.append(f"{tag}: {tb} model P@25 is quoted for {nums.get('p_at_25_model', {}).get('method')}, the file's method is {d['method']}")
        runs = nums.get("test_runs", {}).get("value")
        if runs != len(d["config"].get("test_draws", [])):
            errors.append(f"{tag}: {tb} test_runs = {runs} but the file's config has {len(d['config'].get('test_draws', []))} test draws")
        for s in block.get("trust", []) + block.get("orientation", []):
            for ph in re.findall(r"\{(\w+)\}", s):
                if ph not in {"seeds", "test_runs", "model_hits", "baseline_hits", "total", "inside", "outside"}:
                    errors.append(f"{tag}: {tb} unknown placeholder {{{ph}}}")


def check_analyst_sentences(errors: list[str]) -> None:
    """Run the Node check that compares each queue sentence with its row's columns."""
    node = shutil.which("node")
    if node is None:
        errors.append("check_analyst_sentences: Node is not installed, so the Analyst view sentences were not checked")
        return
    out = subprocess.run([node, str(ROOT / "scripts" / "check_analyst_sentences.mjs")], capture_output=True, text=True)
    lines = [ln for ln in (out.stdout + out.stderr).splitlines() if ln.strip()]
    for ln in lines:
        if not ln.startswith("FAIL "):
            print("  " + ln)
    if out.returncode != 0:
        fails = [ln[5:] for ln in lines if ln.startswith("FAIL ")]
        errors.extend(fails or [f"check_analyst_sentences: exited {out.returncode}: {' | '.join(lines[-3:])}"])


def check_privacy(tag: str, d: dict, errors: list[str]) -> None:
    """No name on any ICIJ node that is not on the sanctions list."""
    unlisted_ids = set()

    def node_row(where: str, r: dict) -> None:
        if r.get("status") in UNLISTED:
            unlisted_ids.add(r["node"])
            if r.get("name") is not None:
                errors.append(f"{tag}: {where} node {r['node']} is not on the list but carries a name")
            disp = r.get("display")
            if disp is not None and not ID_DISPLAY.match(str(disp)):
                errors.append(f"{tag}: {where} node {r['node']} is not on the list but its display is not 'type id'")

    for i, r in enumerate(d["ranked"]):
        node_row(f"ranked[{i}]", r)
    for i, r in enumerate(d["path_subgraph"]["nodes"]):
        node_row(f"path_subgraph.nodes[{i}]", r)
    for i, r in enumerate(d["ranked"]):
        st = (r.get("seed_links") or {}).get("strongest")
        if st and st["seed"] in unlisted_ids:
            errors.append(f"{tag}: ranked[{i}] strongest link names node {st['seed']}, which is not on the list, as a seed")
        if st and st["seed"] in unlisted_ids and st.get("seed_name") is not None:
            errors.append(f"{tag}: ranked[{i}] strongest link carries a name for a node that is not on the list")
    for i, p in enumerate(d["path_subgraph"]["paths"]):
        if p.get("target_status") in UNLISTED or p["target"] in unlisted_ids:
            if p.get("target_name") is not None:
                errors.append(f"{tag}: path {i} target {p['target']} is not on the list but carries target_name")
            disp = p.get("target_display")
            if disp is not None and not ID_DISPLAY.match(str(disp)):
                errors.append(f"{tag}: path {i} target {p['target']} is not on the list but target_display is not 'type id'")
        if p["nearest_seed"] in unlisted_ids and p.get("seed_name") is not None:
            errors.append(f"{tag}: path {i} seed {p['nearest_seed']} is not on the list but carries seed_name")


def main() -> int:
    errors: list[str] = []
    idx = DATA / "index.json"
    if not idx.exists():
        print("FAIL viewer/data/index.json missing; run python scripts/sync_viewer_data.py")
        return 1
    files = json.loads(idx.read_text())["files"]
    for entry in files:
        check_file(entry, errors)
    if not errors:
        check_analyst_content(files, errors)
    if not errors:
        check_analyst_sentences(errors)
    for e in errors:
        print("FAIL " + e)
    print(f"validate_viewer: {len(files)} file(s), {len(errors)} failure(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
