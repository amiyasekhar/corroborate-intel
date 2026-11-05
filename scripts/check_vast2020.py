"""Sanity checks on the VAST 2020 MC1 testbed. Writes results/vast2020/checks.json.

Checks:
  1. every ground-truth node id exists in the big graph (has at least one record)
  2. edge-type counts inside the planted group vs the template mirror counts
  3. degree of positives vs random person nodes
  4. recall of positives within k hops of 5 random person seeds, 10 draws,
     with and without financial edges, k = 1, 2, 3
  5. neighbourhood sizes for the same draws

Usage: python scripts/check_vast2020.py [--no-cache]
"""

import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd

from corroborate.testbeds.vast2020 import (
    ETYPE_NAMES, NODE_TYPE_NAMES, PERSON, TEMPLATE_DIR, build_adjacency, extract_neighborhood,
    infer_node_types, labels, load_edges, subgraph_records,
)

OUT = pathlib.Path("results/vast2020/checks.json")
OUT.parent.mkdir(parents=True, exist_ok=True)
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
res = {"config": {"seeds_per_draw": 5, "draws": 10, "rng_seed": 0, "hops": [1, 2, 3],
                  "adjacency_variants": {"all": "all edge types", "nofin": "all but financial (type 5)"}}}

edges = load_edges()
node_min, node_max = edges.node_range()
n_ids = node_max - node_min + 1
res["graph"] = {"rows": len(edges), "node_id_min": node_min, "node_id_max": node_max,
                "dropped_malformed_rows": edges.meta["dropped_malformed_rows"]}
log("rows", len(edges), "id range", node_min, node_max)

et_counts = np.zeros(7, dtype=np.int64)
for s in range(0, len(edges), 20_000_000):
    et_counts += np.bincount(edges.etype[s:s + 20_000_000].astype(np.int64), minlength=7)[:7]
res["graph"]["records_by_etype"] = {ETYPE_NAMES[e]: int(et_counts[e]) for e in range(7)}
log("records by etype", res["graph"]["records_by_etype"])

adj = {}
for tag, ets in (("all", None), ("nofin", [0, 1, 2, 3, 4, 6])):
    adj[tag] = build_adjacency(edges, etypes=ets)
    log(f"adjacency {tag}: {len(adj[tag].indices):,} directed entries")
deg = {tag: a.degree_all() for tag, a in adj.items()}
res["graph"]["nodes_with_any_record"] = int((deg["all"] > 0).sum())

tp = edges.interim_dir / "node_types.npy"
if tp.exists():
    ntype = np.load(tp)
    type_report = json.loads((edges.interim_dir / "node_types_report.json").read_text())
else:
    ntype, type_report = infer_node_types(edges, node_min, n_ids)
    np.save(tp, ntype)
    (edges.interim_dir / "node_types_report.json").write_text(json.dumps(type_report))
res["graph"]["inferred_node_types"] = type_report
log("node types", type_report)

lab = labels()
pos = lab.positives
off = pos - node_min

# 1. existence
in_range = (pos >= node_min) & (pos <= node_max)
has_rec = np.zeros(len(pos), dtype=bool)
has_rec[in_range] = deg["all"][off[in_range]] > 0
type_match = [int(lab.node_type[p]) == int(ntype[o]) for p, o in zip(pos[has_rec], off[has_rec])]
res["check1_existence"] = {
    "n_positives": int(len(pos)), "n_in_graph": int(has_rec.sum()),
    "missing_ids": pos[~has_rec].tolist(),
    "reviewer_guide_type_matches_inferred_type": int(sum(type_match)),
    "mismatches": [(int(p), int(lab.node_type[p]), int(ntype[o])) for p, o in zip(pos[has_rec], off[has_rec])
                   if int(lab.node_type[p]) != int(ntype[o])][:20],
    "positives_by_type": lab.meta["positives_by_type"],
}
log("check1", {k: v for k, v in res["check1_existence"].items() if k != "mismatches"})

# 2. edge-type counts inside the planted group
recs = subgraph_records(edges, pos, node_min, n_ids)
tmpl = pd.read_csv(TEMPLATE_DIR / "template_edges.csv")
tmpl_counts = tmpl["eType"].value_counts().reindex(range(7), fill_value=0)
def et_hist(mask):
    return {ETYPE_NAMES[e]: int(c) for e, c in enumerate(np.bincount(recs["etype"][mask].astype(np.int64), minlength=7)[:7])}
s1 = np.zeros(n_ids, bool); s1[lab.seed1_match - node_min] = True
q3 = np.zeros(n_ids, bool); q3[lab.q3_hidden_match - node_min] = True
a, b = recs["src"].astype(np.int64) - node_min, recs["dst"].astype(np.int64) - node_min
res["check2_planted_group_edges"] = {
    "template_mirror_counts": {ETYPE_NAMES[e]: int(tmpl_counts[e]) for e in range(7)},
    "records_within_union": et_hist(np.ones(len(a), bool)),
    "records_within_seed1_match": et_hist(s1[a] & s1[b]),
    "records_within_q3_hidden_match": et_hist(q3[a] & q3[b]),
    "n_records_union": int(len(a)),
    "note": "template mirror is from a public team submission, not the official archive",
}
log("check2", res["check2_planted_group_edges"])

# 3. degree of positives vs random persons
rng = np.random.default_rng(0)
persons = np.flatnonzero(ntype == PERSON)
sample = rng.choice(persons, size=min(5000, len(persons)), replace=False)
def quant(x):
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return None
    q = np.percentile(x, [0, 25, 50, 75, 100])
    return {"min": float(q[0]), "q25": float(q[1]), "median": float(q[2]), "q75": float(q[3]), "max": float(q[4]), "n": int(len(x))}
res["check3_degree"] = {}
for tag in adj:
    d = deg[tag]
    byt = {}
    for t, name in NODE_TYPE_NAMES.items():
        ids = np.array([o for p, o in zip(pos, off) if lab.node_type[p] == t and has_rec[np.searchsorted(pos, p)]])
        byt[name] = quant(d[ids]) if len(ids) else None
    pp = np.array([o for p, o in zip(pos, off) if lab.node_type[p] == PERSON])
    samp_med = float(np.median(d[sample]))
    res["check3_degree"][tag] = {
        "positives_by_type": byt,
        "random_persons": quant(d[sample]),
        "fraction_of_person_positives_above_random_median": float((d[pp] > samp_med).mean()),
        "fraction_of_person_positives_above_random_q75": float((d[pp] > np.percentile(d[sample], 75)).mean()),
    }
    log(f"check3 {tag}: person positives", byt["person"], "random", res["check3_degree"][tag]["random_persons"])

# 4 and 5. recall within k hops and neighbourhood sizes
person_pos = lab.of_type([PERSON])
all_pos_set = set(pos.tolist()); person_pos_set = set(person_pos.tolist())
res["check4_recall"] = {}
for tag in adj:
    per_hop = {h: {"recall_person": [], "recall_all": [], "size": []} for h in (1, 2, 3)}
    rng = np.random.default_rng(0)
    for draw in range(10):
        seeds = rng.choice(person_pos, size=5, replace=False)
        for h in (1, 2, 3):
            nb = extract_neighborhood(adj[tag], seeds, hops=h)
            nodes = set(nb.nodes.tolist()) - set(seeds.tolist())
            hp = person_pos_set - set(seeds.tolist()); ha = all_pos_set - set(seeds.tolist())
            per_hop[h]["recall_person"].append(len(nodes & hp) / len(hp))
            per_hop[h]["recall_all"].append(len(nodes & ha) / len(ha))
            per_hop[h]["size"].append(len(nb))
        log(f"check4 {tag} draw {draw}: sizes", [per_hop[h]['size'][-1] for h in (1, 2, 3)],
            "recall_person", [round(per_hop[h]['recall_person'][-1], 3) for h in (1, 2, 3)])
    res["check4_recall"][tag] = {
        str(h): {
            "recall_person_mean": float(np.mean(v["recall_person"])), "recall_person_min": float(np.min(v["recall_person"])),
            "recall_all_mean": float(np.mean(v["recall_all"])),
            "size_mean": float(np.mean(v["size"])), "size_min": int(np.min(v["size"])), "size_max": int(np.max(v["size"])),
        } for h, v in per_hop.items()
    }
    log(f"check4 {tag}", res["check4_recall"][tag])

res["elapsed_s"] = round(time.time() - t0, 1)
OUT.write_text(json.dumps(res, indent=2))
log("wrote", OUT)
