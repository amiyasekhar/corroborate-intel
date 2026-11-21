"""Validate the viewer data under viewer/data/.

Usage: python scripts/validate_viewer.py

Checks, for every file listed in viewer/data/index.json:
1. The copy matches its source export byte for byte (sha256), so the viewer
   never shows stale data.
2. The eight top-level keys are present, and ranked rows, path-subgraph nodes,
   edges and path records carry the fields the viewer reads.
3. Privacy rule (CLAUDE.md), ICIJ only: no node that is not on the sanctions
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

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "viewer" / "data"

TOP_KEYS = ["testbed", "draw", "method", "config", "graph", "ranked", "path_subgraph", "residuals"]
RANKED_KEYS = ["rank", "node", "type", "status", "scores"]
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
    for e in errors:
        print("FAIL " + e)
    print(f"validate_viewer: {len(files)} file(s), {len(errors)} failure(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
