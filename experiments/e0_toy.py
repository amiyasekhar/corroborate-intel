"""E0: hand-built 12-node toy graph. Illustrative only, not evidence.

Story. The analyst knows one member of a cell, a1. Edge weights stand for
how much each link is trusted; here they are made up for illustration.

  - cell a1..a4, linked by strong multi-channel ties (0.9)
  - b: linked to two cell members by moderate ties (0.5 each): corroborated twice
  - c: linked to a1 only, by one moderate tip (0.6): a single uncorroborated link
  - H: a hub (a big company everyone deals with), weak ties (0.3) to many
  - n1..n5: an ordinary ring, tied to each other (0.8) and to H (0.3)

Ground truth for the toy: {a2, a3, a4, b} are the positives. Seed: a1.

Usage: python experiments/e0_toy.py [prior] [h_max]
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from corroborate.baselines import degree, neighborhood_count, weighted_shortest_path
from corroborate.exact import brute_force_marginals, variable_elimination_marginals
from corroborate.lbp import run_lbp
from corroborate.metrics import average_precision, precision_at_k
from corroborate.model import build_mrf
from corroborate.paths import evidence_path

names = ["a1", "a2", "a3", "a4", "H", "n1", "n2", "n3", "n4", "n5", "b", "c"]
ix = {s: i for i, s in enumerate(names)}
E = [("a1", "a2", .9), ("a1", "a3", .9), ("a2", "a3", .9), ("a2", "a4", .9), ("a3", "a4", .9),
     ("b", "a3", .5), ("b", "a4", .5), ("c", "a1", .6),
     ("H", "a1", .3), ("H", "a2", .3), ("H", "n1", .3), ("H", "n2", .3), ("H", "n3", .3),
     ("n1", "n2", .8), ("n2", "n3", .8), ("n3", "n4", .8), ("n4", "n5", .8), ("n1", "n5", .8)]
n = len(names)
edges = np.array([(ix[a], ix[b]) for a, b, _ in E])
w = np.array([x for *_, x in E])
seed = [ix["a1"]]
truth = {"a2", "a3", "a4", "b"}


def toy_graph():
    """The 12-node toy: names, edges (E,2), weights (E,), seed list, truth set."""
    return names, edges, w, seed, truth


def main():
    PRIOR = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    H_MAX = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
    print(f"prior on unknown nodes = {PRIOR}, h_max = {H_MAX}, seed = a1")

    mrf_w = build_mrf(n, edges, w, prior=PRIOR, seeds_pos=seed, h_max=H_MAX)
    mrf_u = build_mrf(n, edges, np.ones(len(w)), prior=PRIOR, seeds_pos=seed, h_max=H_MAX)
    lbp_w = run_lbp(mrf_w, damping=0.5, max_iter=500, tol=1e-10)
    lbp_u = run_lbp(mrf_u, damping=0.5, max_iter=500, tol=1e-10)
    exact = brute_force_marginals(mrf_w)[:, 1]
    ve, width = variable_elimination_marginals(mrf_w)
    nc = neighborhood_count(n, edges, seed, hops=2)
    sp = weighted_shortest_path(n, edges, w, seed)
    dg = degree(n, edges)

    print(f"weighted LBP converged={lbp_w.converged} in {lbp_w.iterations} sweeps; "
          f"uniform LBP converged={lbp_u.converged} in {lbp_u.iterations}; "
          f"VE induced width={width}; max |VE - brute force| = {np.abs(ve[:, 1] - exact).max():.1e}")
    print(f"max |LBP-w - exact| = {np.abs(lbp_w.p1 - exact).max():.4f}  (graph has cycles)")
    print()
    print(f"{'node':5}{'truth':>6}{'exact':>8}{'LBP-w':>8}{'LBP-u':>8}{'SP':>8}{'2hop':>6}{'deg':>5}")
    for i, s in enumerate(names):
        if i in seed:
            continue
        print(f"{s:5}{('yes' if s in truth else ''):>6}{exact[i]:8.3f}{lbp_w.p1[i]:8.3f}{lbp_u.p1[i]:8.3f}"
              f"{sp[i]:8.2f}{nc[i]:6.0f}{dg[i]:5.0f}")

    cand = np.array([i for i in range(n) if i not in seed])
    labels = np.array([names[i] in truth for i in cand])
    print()
    print(f"{'method':14}{'top-4':40}{'AP':>7}{'P@4':>7}")
    for label, sc in [("exact", exact), ("LBP weighted", lbp_w.p1), ("LBP uniform", lbp_u.p1),
                      ("shortest path", sp), ("2-hop count", nc), ("degree", dg)]:
        order = sorted(cand, key=lambda i: -sc[i])
        top4 = ", ".join(names[i] for i in order[:4])
        ap = average_precision(sc[cand], labels, seed=0)
        p4 = precision_at_k(sc[cand], labels, 4, seed=0)
        print(f"{label:14}{top4:40}{ap:7.3f}{p4:7.3f}")

    print()
    path, cost, expanded = evidence_path(n, edges, w, lbp_w.p1, ix["a1"], ix["b"])
    print("evidence path a1 -> b:", " -> ".join(names[p] for p in path),
          f"(cost {cost:.3f}, {expanded} nodes expanded)")


if __name__ == "__main__":
    main()
