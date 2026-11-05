"""Stage 0: tiny end-to-end example (hand-built, illustrative only, NOT evidence).

Story: analyst knows one member of a cell (a1). Edge weights stand for how much
we trust each link; here they are made up for illustration.
  - cell a1..a4, linked by strong multi-channel ties (0.9)
  - b: linked to two cell members by moderate ties (0.5 each)  -> corroborated twice
  - c: linked to a1 only, by one moderate tip (0.6)            -> single uncorroborated link
  - H: a hub (e.g. a big company everyone deals with), weak ties (0.3) to many
  - n1..n5: an ordinary group, tied to each other and to H
Ground truth for this toy: {a2, a3, a4, b} are positives.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from corroborate.model import build_mrf
from corroborate.lbp import run_lbp
from corroborate.exact import brute_force_marginals, variable_elimination_marginals
from corroborate.baselines import neighborhood_count, weighted_shortest_path
from corroborate.paths import evidence_path

names = ["a1", "a2", "a3", "a4", "H", "n1", "n2", "n3", "n4", "n5", "b", "c"]
ix = {s: i for i, s in enumerate(names)}
E = [("a1", "a2", .9), ("a1", "a3", .9), ("a2", "a3", .9), ("a2", "a4", .9), ("a3", "a4", .9),
     ("b", "a3", .5), ("b", "a4", .5), ("c", "a1", .6),
     ("H", "a1", .3), ("H", "a2", .3), ("H", "n1", .3), ("H", "n2", .3), ("H", "n3", .3),
     ("n1", "n2", .8), ("n2", "n3", .8), ("n3", "n4", .8), ("n4", "n5", .8), ("n1", "n5", .8)]
edges = np.array([(ix[a], ix[b]) for a, b, _ in E]); w = np.array([x for *_, x in E])
seed = [ix["a1"]]; truth = {"a2", "a3", "a4", "b"}

PRIOR = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
H_MAX = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
print(f"prior on unknown nodes = {PRIOR}, h_max = {H_MAX}")
mrf_w = build_mrf(len(names), edges, w, prior=PRIOR, seeds_pos=seed, h_max=H_MAX)
mrf_u = build_mrf(len(names), edges, np.ones(len(w)), prior=PRIOR, seeds_pos=seed, h_max=H_MAX)
lbp_w, lbp_u = run_lbp(mrf_w, damping=0.5, max_iter=500, tol=1e-10), run_lbp(mrf_u, damping=0.5, max_iter=500, tol=1e-10)
exact = brute_force_marginals(mrf_w)[:, 1]
ve, width = variable_elimination_marginals(mrf_w)
nc = neighborhood_count(len(names), edges, seed, hops=2)
sp = weighted_shortest_path(len(names), edges, w, seed)

print(f"weighted LBP converged={lbp_w.converged} in {lbp_w.iterations} iterations; "
      f"VE induced width={width}; |VE - brute force| max = {np.abs(ve[:,1]-exact).max():.1e}")
print(f"{'node':5}{'truth':>6}{'exact':>8}{'LBP-w':>8}{'LBP-u':>8}{'2hop':>6}{'SP':>8}")
for i, s in enumerate(names):
    if i in seed: continue
    print(f"{s:5}{('yes' if s in truth else ''):>6}{exact[i]:8.3f}{lbp_w.p1[i]:8.3f}{lbp_u.p1[i]:8.3f}"
          f"{nc[i]:6.0f}{sp[i]:8.2f}")
print(f"max |LBP - exact| = {np.abs(lbp_w.p1 - exact).max():.4f}  (graph has cycles, so not zero)")

def order(scores):
    cand = [i for i in range(len(names)) if i not in seed]
    return [names[i] for i in sorted(cand, key=lambda i: -scores[i])]
for label, sc in [("exact", exact), ("LBP weighted", lbp_w.p1), ("LBP uniform", lbp_u.p1),
                  ("shortest path", sp), ("2-hop count", nc)]:
    print(f"{label:14} top-4: {order(sc)[:4]}")

path, cost, expanded = evidence_path(len(names), edges, w, lbp_w.p1, ix["a1"], ix["b"])
print("evidence path a1 -> b:", " -> ".join(names[p] for p in path), f"(cost {cost:.2f}, {expanded} nodes expanded)")
