"""Testbed 2 experiments (ICIJ Offshore Leaks + OpenSanctions). Config experiments/configs/icij.json.

Usage:
    python experiments/run_icij.py SCAN TRIV E1 E2 E5 E7 [E6] [--draws N] [--override KEY=JSON] [--suffix S]

Everything writes under results/icij/<name>/results.json with the config
embedded; figures under docs/figures/icij_*.png. Nothing here touches the
VAST results or constants.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from dataclasses import dataclass

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from scipy.stats import spearmanr

from corroborate.baselines import max_direct_edge, neighborhood_count, sum_direct_edges, weighted_shortest_path
from corroborate.exact import brute_force_marginals, min_degree_order, variable_elimination_marginals
from corroborate.graph import extract_neighborhood
from corroborate.lbp import run_lbp
from corroborate.metrics import rank_order, tie_rank_ranges
from corroborate.model import build_mrf
from corroborate.paths import evidence_path
from corroborate.testbeds.icij import (
    NODE_TYPE_NAME, WEIGHT_SCHEMES, CollapsedEdges, build_adjacency, collapse, entity_metrics, entity_ranking, hub_mask, labels,
    load_graph, make_split, remove_address_edges, remove_duplicate_links,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "icij"
FIG = ROOT / "docs" / "figures"
T0 = time.time()
SUFFIX = ""


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------

class Context:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        g0 = load_graph()
        g1 = remove_duplicate_links(g0)
        self.g_dedup = g1
        self.g = remove_address_edges(g1) if cfg.get("address_edges", "drop") == "drop" else g1
        self.hub, self.hub_threshold = hub_mask(self.g, cfg["hub_percentile"])
        self.adj = build_adjacency(self.g)
        self.deg = self.adj.degree_all()
        self.lab = labels()
        self.pos_local = self.g.local(self.lab.positive_nodes)
        self.raw_meta = g0.meta

    def summary(self) -> dict:
        g = self.g
        return {"nodes": g.n, "edges_after_filters": g.n_edges, "edge_filters": g.meta.get("edge_filters"), "address_edges": self.cfg.get("address_edges", "drop"),
                "hub_percentile": self.cfg["hub_percentile"], "hub_degree_threshold": self.hub_threshold, "n_hubs": int(self.hub.sum()),
                "hubs_by_type": {NODE_TYPE_NAME[int(t)]: int(c) for t, c in zip(*np.unique(g.node_type[self.hub], return_counts=True))},
                "degree_nonzero_nodes": int((self.deg > 0).sum()), "degree_mean": float(self.deg[self.deg > 0].mean()), "degree_median": float(np.median(self.deg[self.deg > 0]))}


# ---------------------------------------------------------------------------
# Working graph per draw
# ---------------------------------------------------------------------------

@dataclass
class WorkingGraph:
    draw: int
    seed_fraction: float
    nodes: np.ndarray            # local indices in ctx.g, sorted
    hop: np.ndarray
    seeds_local: np.ndarray      # positions within `nodes`
    ce: CollapsedEdges           # pairs as positions within `nodes`
    split: object
    reach: dict
    dropped: dict

    @property
    def n(self) -> int:
        return len(self.nodes)

    def pos_of(self, local_ids) -> np.ndarray:
        """positions within `nodes` of ctx-local ids; -1 if absent."""
        p = np.searchsorted(self.nodes, local_ids)
        p = np.clip(p, 0, self.n - 1)
        return np.where(self.nodes[p] == local_ids, p, -1)


def reachability(ctx: Context, seed_local: np.ndarray, held_nodes_local: np.ndarray, hops: int, with_hubs: bool) -> set:
    """Set of held-out ctx-local node ids within `hops` of a seed (BFS, uncapped)."""
    nb = extract_neighborhood(ctx.adj, seed_local, hops=hops, no_expand=None if with_hubs else ctx.hub)
    return set(np.intersect1d(nb.nodes, held_nodes_local).tolist())


def working_graph(ctx: Context, draw: int, seed_fraction: float) -> WorkingGraph:
    cfg = ctx.cfg
    rng = np.random.default_rng(draw)
    split = make_split(ctx.lab, seed_fraction, rng, in_graph=ctx.g.node_ids)
    seed_local = ctx.g.local(split.seed_nodes); seed_local = seed_local[seed_local >= 0]
    held_local = ctx.g.local(split.heldout_nodes); held_local = held_local[held_local >= 0]
    # reachability bound: held-out entities with any node within `hops` of a seed
    def ents(reached_local):
        ids = ctx.g.node_ids[np.array(sorted(reached_local), dtype=np.int64)] if reached_local else np.empty(0, np.int64)
        return {ctx.lab.node_entity[int(i)] for i in ids}
    r_nohub = ents(reachability(ctx, seed_local, held_local, cfg["hops"], with_hubs=True))
    r_hub = ents(reachability(ctx, seed_local, held_local, cfg["hops"], with_hubs=False))
    nb = extract_neighborhood(ctx.adj, seed_local, hops=cfg["hops"], max_nodes=cfg["max_nodes"], rng=np.random.default_rng(draw), no_expand=ctx.hub)
    nodes = nb.nodes
    member = np.zeros(ctx.g.n, bool); member[nodes] = True
    em = member[ctx.g.src] & member[ctx.g.dst]
    ce = collapse(ctx.g, em)
    ce.pairs = np.searchsorted(nodes, ce.pairs)
    seeds_pos = np.searchsorted(nodes, np.intersect1d(seed_local, nodes))
    in_graph = ents(set(np.intersect1d(held_local, nodes).tolist()))
    reach = {"heldout_entities": len(split.heldout_entities), "reachable_2hop_ignoring_hub_rule": len(r_nohub), "reachable_2hop_with_hub_rule": len(r_hub),
             "retained_in_working_graph": len(in_graph), "reachable_entities": sorted(r_hub), "retained_entities": sorted(in_graph)}
    return WorkingGraph(draw=draw, seed_fraction=seed_fraction, nodes=nodes, hop=nb.hop, seeds_local=seeds_pos, ce=ce, split=split, reach=reach, dropped=nb.dropped)


def graph_summary(ctx: Context, wg: WorkingGraph) -> dict:
    deg = np.bincount(wg.ce.pairs.ravel(), minlength=wg.n)
    return {"draw": wg.draw, "seed_fraction": wg.seed_fraction, "n_nodes": wg.n, "n_edges": int(len(wg.ce)), "degree_mean": float(deg.mean()), "degree_median": float(np.median(deg)),
            "n_seed_entities": wg.split.meta["n_seed_entities"], "n_seed_nodes_in_graph": int(len(wg.seeds_local)), "n_seed_nodes": wg.split.meta["n_seed_nodes"],
            "hop_counts": {str(int(h)): int((wg.hop == h).sum()) for h in np.unique(wg.hop)}, "dropped_by_cap": wg.dropped, "capped": wg.dropped.get("count", 0) > 0,
            "nodes_by_type": {NODE_TYPE_NAME[int(t)]: int(c) for t, c in zip(*np.unique(ctx.g.node_type[wg.nodes], return_counts=True))},
            "hubs_in_graph": int(ctx.hub[wg.nodes].sum()), "self_loops_dropped": wg.ce.self_loops_dropped,
            **{k: v for k, v in wg.reach.items() if not k.endswith("_entities")}}


# ---------------------------------------------------------------------------
# Methods and metrics
# ---------------------------------------------------------------------------

def weights_for(wg: WorkingGraph, scheme: str):
    return WEIGHT_SCHEMES[scheme](wg.ce, wg.n)


def run_lbp_on(ctx: Context, wg: WorkingGraph, scheme: str, h_max: float, prior=None, damping=None, max_iter=None, tol=None, ce=None):
    cfg = ctx.cfg
    ce = wg.ce if ce is None else ce
    w, consts = WEIGHT_SCHEMES[scheme](ce, wg.n)
    mrf = build_mrf(wg.n, ce.pairs, w, cfg["prior"] if prior is None else prior, seeds_pos=wg.seeds_local, h_max=h_max)
    t = time.time()
    res = run_lbp(mrf, damping=cfg["damping"] if damping is None else damping, max_iter=cfg["max_iter"] if max_iter is None else max_iter, tol=cfg["tol"] if tol is None else tol)
    wdeg = np.bincount(ce.pairs.ravel(), weights=np.concatenate([w, w]), minlength=wg.n)
    unl = np.ones(wg.n, bool); unl[wg.seeds_local] = False
    info = {"converged": res.converged, "iterations": res.iterations, "residuals": [float(r) for r in res.residuals], "seconds": round(time.time() - t, 2),
            "weights": consts, "h_max": h_max, "coupling_ratio_2h_mean_weighted_degree": float(2 * h_max * wdeg.mean()),
            "mean_effective_weight": float(w.mean()), "median_belief_unlabelled": float(np.median(res.p1[unl])), "frac_unlabelled_above_0.99": float(np.mean(res.p1[unl] > 0.99))}
    return res.p1, info, w


def score_methods(ctx: Context, wg: WorkingGraph, method_names=None, ce=None) -> tuple[dict, dict]:
    cfg = ctx.cfg
    ce = wg.ce if ce is None else ce
    scores, info, cache = {}, {}, {}
    for m in cfg["methods"]:
        if method_names is not None and m["name"] not in method_names:
            continue
        if m["kind"] == "lbp":
            if m["h_max"] is None:
                raise SystemExit(f"h_max for {m['name']} is not fixed; run SCAN and write it into the config first")
            p1, inf, _ = run_lbp_on(ctx, wg, m["scheme"], m["h_max"], ce=ce)
            scores[m["name"]], info[m["name"]] = p1, inf
            continue
        sch = m.get("scheme", "reltype")
        if sch not in cache:
            cache[sch] = WEIGHT_SCHEMES[sch](ce, wg.n)[0]
        w = cache[sch]
        k = m["kind"]
        if k == "shortest_path":
            scores[m["name"]] = weighted_shortest_path(wg.n, ce.pairs, w, wg.seeds_local)
        elif k == "max_direct_edge":
            scores[m["name"]] = max_direct_edge(wg.n, ce.pairs, w, wg.seeds_local)
        elif k == "sum_direct_edges":
            scores[m["name"]] = sum_direct_edges(wg.n, ce.pairs, w, wg.seeds_local)
        elif k == "two_hop_count":
            scores[m["name"]] = neighborhood_count(wg.n, ce.pairs, wg.seeds_local, hops=2)
        elif k == "degree":
            scores[m["name"]] = ctx.deg[wg.nodes].astype(np.float64)
        else:
            raise ValueError(k)
    return scores, info


def evaluate(ctx: Context, wg: WorkingGraph, scores: dict, tie_seed: int) -> dict:
    """Entity-level metrics over the candidate set (non-seed nodes of the working graph)."""
    cfg = ctx.cfg
    cand = np.ones(wg.n, bool); cand[wg.seeds_local] = False
    cand_idx = np.flatnonzero(cand)
    held = set(wg.split.heldout_entities)
    n_full = len(held); n_reach = wg.reach["reachable_2hop_with_hub_rule"]; n_in = wg.reach["retained_in_working_graph"]
    out = {"n_candidates": int(len(cand_idx)), "n_heldout_full": n_full, "n_heldout_reachable": n_reach, "n_heldout_in_graph": n_in,
           "base_rate_AP_approx": (n_in / len(cand_idx)) if len(cand_idx) else float("nan")}
    for name, s in scores.items():
        order = cand_idx[rank_order(s[cand_idx], tie_seed)]
        hits = entity_ranking(ctx.g.node_ids[wg.nodes[order]], ctx.lab.node_entity, held)
        out[name] = entity_metrics(hits, n_full, n_reach, n_in, ks=tuple(cfg["precision_at"]))
    return out


def mean_sd(values):
    v = np.array(values, dtype=float)
    return {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1)) if len(v) > 1 else float("nan")}


def aggregate(per_draw: list[dict]) -> dict:
    out = {}
    for k, v in per_draw[0].items():
        if isinstance(v, dict):
            out[k] = {kk: mean_sd([d[k][kk] for d in per_draw]) for kk in v}
        else:
            out[k] = mean_sd([d[k] for d in per_draw])
    return out


def write(name: str, payload: dict):
    d = OUT / (name + SUFFIX)
    d.mkdir(parents=True, exist_ok=True)
    (d / "results.json").write_text(json.dumps(payload, indent=1))
    log(f"wrote {d / 'results.json'}")


def base_payload(ctx: Context, exp: str) -> dict:
    return {"experiment": exp, "testbed": "icij", "config": ctx.cfg, "run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "graph": ctx.summary(),
            "raw_counts": {k: v for k, v in ctx.raw_meta.items() if k not in ("rel_types", "links", "sources")}, "labels_meta": ctx.lab.meta}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    return plt


LABELS = {"lbp_reltype": "LBP raw reltype", "lbp_uniform": "LBP uniform", "lbp_norm": "LBP norm (degree-normalised)", "shortest_path": "shortest path",
          "max_direct_edge": "max direct edge", "sum_direct_edges": "sum direct edges", "two_hop_count": "2-hop count", "degree": "degree"}
COLORS = {"lbp_reltype": "#1f77b4", "lbp_uniform": "#aec7e8", "lbp_norm": "#2ca02c", "shortest_path": "#bcbd22", "max_direct_edge": "#17becf",
          "sum_direct_edges": "#e377c2", "two_hop_count": "#ff7f0e", "degree": "#d62728"}


# ---------------------------------------------------------------------------
# SCAN: label-free saturation scan and corroboration test (draw 0)
# ---------------------------------------------------------------------------

def SCAN(ctx: Context, draws):
    cfg = ctx.cfg
    e = cfg["SCAN"]
    wg = working_graph(ctx, e["draw"], cfg["seed_fraction"])
    deg = np.bincount(wg.ce.pairs.ravel(), minlength=wg.n)
    unl = np.ones(wg.n, bool); unl[wg.seeds_local] = False
    out = {"draw": e["draw"], "graph": graph_summary(ctx, wg), "scan": {}, "chosen_h_max": {}}
    for scheme in ("reltype", "norm_reltype"):
        rows = []
        for h in e["h_max"]:
            p1, info, w = run_lbp_on(ctx, wg, scheme, h)
            b = p1[unl]
            rows.append({"h_max": h, "median": float(np.median(b)), "q90": float(np.percentile(b, 90)), "max": float(b.max()), "frac_above_0.99": float(np.mean(b > 0.99)),
                         "frac_moved": float(np.mean(np.abs(b - cfg["prior"]) > 1e-6)), "spearman_degree": float(spearmanr(b, deg[unl]).correlation),
                         "sweeps": info["iterations"], "converged": info["converged"], "coupling_ratio": info["coupling_ratio_2h_mean_weighted_degree"]})
            log(f"SCAN {scheme} h={h}: median {rows[-1]['median']:.4f} max {rows[-1]['max']:.4f} >0.99 {rows[-1]['frac_above_0.99']:.4f} rho(deg) {rows[-1]['spearman_degree']:.2f} sweeps {info['iterations']} ratio {info['coupling_ratio_2h_mean_weighted_degree']:.3f}")
        ok = [r["h_max"] for r in rows if r["frac_above_0.99"] < e["saturation_limit"] and r["converged"]]
        out["scan"][scheme] = rows
        out["chosen_h_max"][scheme] = max(ok) if ok else None
        log(f"SCAN {scheme}: largest h_max with frac>0.99 below {e['saturation_limit']}: {out['chosen_h_max'][scheme]}")
    out["corroboration"] = corroboration_test(ctx, wg, out["chosen_h_max"])
    write("SCAN", {**base_payload(ctx, "SCAN"), **out})
    fig_scan(out)


def corroboration_test(ctx: Context, wg: WorkingGraph, chosen: dict) -> dict:
    """Among unlabelled nodes, compare the belief excess of nodes with exactly two
    seed neighbours to what the linear expansion predicts from one-seed-neighbour
    nodes of the same edge weights, and to one-seed-neighbour nodes whose single
    edge weight equals the two-edge total."""
    cfg = ctx.cfg
    result = {}
    is_seed = np.zeros(wg.n, bool); is_seed[wg.seeds_local] = True
    for scheme in ("reltype", "norm_reltype"):
        h = chosen.get(scheme)
        if h is None:
            continue
        p1, info, w = run_lbp_on(ctx, wg, scheme, h)
        a, b = wg.ce.pairs[:, 0], wg.ce.pairs[:, 1]
        # per node: list of seed-edge weights
        seed_edges = {}
        for i, j, wi in zip(a, b, w):
            if is_seed[j] and not is_seed[i]:
                seed_edges.setdefault(int(i), []).append(float(wi))
            if is_seed[i] and not is_seed[j]:
                seed_edges.setdefault(int(j), []).append(float(wi))
        deg = np.bincount(wg.ce.pairs.ravel(), minlength=wg.n)
        excess = p1 - cfg["prior"]
        r = lambda x: round(float(x), 4)
        nd = 2 if scheme == "reltype" else 4
        res = {"h_max": h, "coupling_ratio": info["coupling_ratio_2h_mean_weighted_degree"]}
        for variant, strict in (("only_seed_neighbours", True), ("any_other_neighbours", False)):
            one = {}
            for i, ws in seed_edges.items():
                if len(ws) == 1 and (deg[i] == 1 or not strict):
                    one.setdefault(round(ws[0], nd), []).append(excess[i])
            one_mean = {k: float(np.mean(v)) for k, v in one.items() if len(v) >= 3}
            two_obs, two_pred, two_rows = [], [], []
            for i, ws in seed_edges.items():
                if len(ws) == 2 and (deg[i] == 2 or not strict):
                    k1, k2 = round(ws[0], nd), round(ws[1], nd)
                    if k1 in one_mean and k2 in one_mean:
                        two_obs.append(excess[i]); two_pred.append(one_mean[k1] + one_mean[k2]); two_rows.append((k1, k2, excess[i]))
            strong = [(ex, one_mean[round(k1 + k2, nd)]) for k1, k2, ex in two_rows if round(k1 + k2, nd) in one_mean]
            res[variant] = {"n_one_seed_neighbour_nodes": int(sum(len(v) for v in one.values())), "n_two_seed_neighbour_nodes": len(two_obs),
                            "one_neighbour_excess_by_weight": {str(k): r(v) for k, v in sorted(one_mean.items())},
                            "two_neighbour_mean_excess_observed": r(np.mean(two_obs)) if two_obs else None,
                            "two_neighbour_mean_excess_linear_prediction": r(np.mean(two_pred)) if two_pred else None,
                            "superadditivity_ratio_observed_over_linear": r(np.mean(two_obs) / np.mean(two_pred)) if two_pred and np.mean(two_pred) != 0 else None,
                            "two_moderate_vs_one_strong": {"n": len(strong), "mean_excess_two_edges": r(np.mean([x[0] for x in strong])) if strong else None,
                                                           "mean_excess_one_edge_same_total_weight": r(np.mean([x[1] for x in strong])) if strong else None}}
        for variant in ("only_seed_neighbours", "any_other_neighbours"):
            v = res[variant]
            log(f"corroboration {scheme} [{variant}]: ratio {res['coupling_ratio']:.3f}; one-nbr nodes {v['n_one_seed_neighbour_nodes']} two-nbr nodes {v['n_two_seed_neighbour_nodes']}; observed {v['two_neighbour_mean_excess_observed']} vs linear {v['two_neighbour_mean_excess_linear_prediction']} (x{v['superadditivity_ratio_observed_over_linear']}); two-vs-one-strong {v['two_moderate_vs_one_strong']}; one-nbr by w {v['one_neighbour_excess_by_weight']}")
        result[scheme] = res
    return result


def fig_scan(out):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for scheme, mk in (("reltype", "o"), ("norm_reltype", "s")):
        rows = out["scan"][scheme]
        hs = [r["h_max"] for r in rows]
        axes[0].plot(hs, [r["median"] for r in rows], marker=mk, label=scheme)
        axes[1].plot(hs, [r["frac_above_0.99"] for r in rows], marker=mk, label=scheme)
    for ax, yl in ((axes[0], "median belief of unlabelled nodes"), (axes[1], "fraction of unlabelled nodes above 0.99")):
        ax.set_xscale("log"); ax.set_xlabel("h_max"); ax.set_ylabel(yl); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    axes[0].set_title("ICIJ saturation scan, draw-0 working graph (no labels)"); axes[1].set_title("ICIJ saturation")
    fig.tight_layout(); fig.savefig(FIG / "icij_scan.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------------------
# TRIV: proximity-triviality check on development draws
# ---------------------------------------------------------------------------

def TRIV(ctx: Context, draws):
    cfg = ctx.cfg
    per = []
    for d in cfg["dev_draws"]:
        wg = working_graph(ctx, d, cfg["seed_fraction"])
        scores, _ = score_methods(ctx, wg, method_names=["two_hop_count", "degree", "max_direct_edge"])
        met = evaluate(ctx, wg, scores, tie_seed=d)
        per.append({"draw": d, "graph": graph_summary(ctx, wg), "metrics": met})
        log(f"TRIV draw {d}: base rate {met['base_rate_AP_approx']:.4f} two_hop_count AP {met['two_hop_count']['AP']:.3f} degree AP {met['degree']['AP']:.3f} max_direct {met['max_direct_edge']['AP']:.3f} | heldout {met['n_heldout_full']} reachable {met['n_heldout_reachable']} in graph {met['n_heldout_in_graph']}; nodes {wg.n} edges {len(wg.ce)}")
    write("TRIV", {**base_payload(ctx, "TRIV"), "runs": per, "summary": aggregate([p["metrics"] for p in per])})


# ---------------------------------------------------------------------------
# E1
# ---------------------------------------------------------------------------

def E1(ctx: Context, draws):
    cfg = ctx.cfg
    runs = []
    for d in draws:
        wg = working_graph(ctx, d, cfg["seed_fraction"])
        scores, info = score_methods(ctx, wg)
        met = evaluate(ctx, wg, scores, tie_seed=d)
        runs.append({"draw": d, "split": "dev" if d in cfg["dev_draws"] else "test", "graph": graph_summary(ctx, wg), "lbp": info, "metrics": met})
        log(f"E1 draw {d} ({runs[-1]['split']}): " + " ".join(f"{k}={met[k]['AP']:.3f}" for k in scores) + f" | nodes {wg.n} edges {len(wg.ce)} heldout {met['n_heldout_full']} reach {met['n_heldout_reachable']} in {met['n_heldout_in_graph']}")
    payload = base_payload(ctx, "E1")
    payload["runs"] = runs
    for split in ("dev", "test"):
        rs = [r for r in runs if r["split"] == split]
        if rs:
            payload[f"summary_{split}"] = aggregate([r["metrics"] for r in rs])
            payload[f"coupling_{split}"] = {k: float(np.mean([r["lbp"][k]["coupling_ratio_2h_mean_weighted_degree"] for r in rs])) for k in rs[0]["lbp"]}
    write("E1", payload)
    fig_E1(payload)


def fig_E1(p):
    plt = _plt()
    split = "test" if "summary_test" in p else "dev"
    rs = [r for r in p["runs"] if r["split"] == split]
    methods = [m["name"] for m in p["config"]["methods"]]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(methods))
    means = [p[f"summary_{split}"][m]["AP"]["mean"] for m in methods]; sds = [p[f"summary_{split}"][m]["AP"]["sd"] for m in methods]
    ax.bar(x, means, yerr=sds, capsize=3, color=[COLORS.get(m, "gray") for m in methods])
    ax.set_xticks(x); ax.set_xticklabels([LABELS.get(m, m) for m in methods], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("AP over held-out sanctioned entities"); ax.set_title(f"ICIJ E1: mean AP ± sample sd over {len(rs)} {split} draws"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "icij_E1_ap.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------------------
# E2
# ---------------------------------------------------------------------------

def E2(ctx: Context, draws):
    cfg = ctx.cfg
    names = cfg["E2"]["methods"]
    out = {}
    for f in cfg["E2"]["seed_fractions"]:
        per = []
        for d in cfg["E2"]["draws"]:
            wg = working_graph(ctx, d, f)
            scores, info = score_methods(ctx, wg, method_names=names)
            met = evaluate(ctx, wg, scores, tie_seed=d)
            per.append({"draw": d, "graph": graph_summary(ctx, wg), "metrics": met, "lbp": {k: {kk: vv for kk, vv in v.items() if kk != "residuals"} for k, v in info.items()}})
            log(f"E2 f={f} draw {d}: " + " ".join(f"{k}={met[k]['AP']:.3f}" for k in scores) + f" | heldout {met['n_heldout_full']} in graph {met['n_heldout_in_graph']}")
        out[str(f)] = {"runs": per, "summary": aggregate([x["metrics"] for x in per])}
    payload = base_payload(ctx, "E2"); payload["by_fraction"] = out
    write("E2", payload)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    fr = sorted(out, key=float)
    for m in names:
        ax.errorbar([float(f) for f in fr], [out[f]["summary"][m]["AP"]["mean"] for f in fr], yerr=[out[f]["summary"][m]["AP"]["sd"] for f in fr], marker="o", capsize=2,
                    label=LABELS.get(m, m), color=COLORS.get(m), ls="-" if m.startswith("lbp") else "--")
    ax.set_xlabel("seed fraction of sanctioned entities"); ax.set_ylabel("AP over held-out entities"); ax.set_title(f"ICIJ E2: seed budget, test draws {cfg['E2']['draws']}")
    ax.legend(fontsize=7); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(FIG / "icij_E2_seed_budget.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------------------
# E5
# ---------------------------------------------------------------------------

def E5(ctx: Context, draws):
    cfg = ctx.cfg
    e = cfg["E5"]
    wg = working_graph(ctx, e["draw"], cfg["seed_fraction"])
    rng = np.random.default_rng(e["rng_seed"])
    adj = [[] for _ in range(wg.n)]
    for k, (a, b) in enumerate(wg.ce.pairs):
        adj[a].append((b, k)); adj[b].append((a, k))
    seeds_with_edges = [int(s) for s in wg.seeds_local if adj[s]]
    subs, refused, attempts = [], 0, 0
    while len(subs) < e["n_subgraphs"] and attempts < 50 * e["n_subgraphs"]:
        attempts += 1
        size = int(rng.integers(e["size_min"], e["size_max"] + 1))
        cur = start = int(rng.choice(seeds_with_edges)); nodes = [start]; seen = {start}; steps = 0
        while len(nodes) < size and steps < 100 * size:
            steps += 1
            if not adj[cur]:
                cur = start; continue
            cur, _ = adj[cur][rng.integers(len(adj[cur]))]
            if cur not in seen:
                seen.add(cur); nodes.append(cur)
        if len(nodes) < size:
            continue
        nodes = np.array(sorted(nodes)); pos = {int(v): i for i, v in enumerate(nodes)}
        sel = np.array(sorted({k for v in nodes for (u, k) in adj[v] if u in pos and v < u}))
        sub_edges = np.array([[pos[int(wg.ce.pairs[k, 0])], pos[int(wg.ce.pairs[k, 1])]] for k in sel])
        n = len(nodes); _, width = min_degree_order(n, sub_edges)
        if width > e["max_width"]:
            refused += 1; continue
        subs.append((n, sub_edges, sel, [pos[int(s)] for s in wg.seeds_local if int(s) in pos]))
    results = {}
    for m in cfg["methods"]:
        if m["kind"] != "lbp" or m["scheme"] == "uniform":
            continue
        w_all, _ = weights_for(wg, m["scheme"])
        rows = []
        for n, sub_edges, sel, seeds_sub in subs:
            mrf = build_mrf(n, sub_edges, w_all[sel], cfg["prior"], seeds_pos=seeds_sub, h_max=m["h_max"])
            res = run_lbp(mrf, damping=cfg["damping"], max_iter=cfg["max_iter"], tol=1e-8)
            t = time.time(); bf = brute_force_marginals(mrf); t_bf = time.time() - t
            t = time.time(); ve, width = variable_elimination_marginals(mrf); t_ve = time.time() - t
            err = np.abs(res.beliefs - bf)
            rows.append({"n": n, "edges": int(len(sub_edges)), "cycles": int(len(sub_edges) - n + 1), "induced_width": int(width), "n_seeds": len(seeds_sub),
                         "lbp_converged": res.converged, "lbp_iterations": res.iterations, "max_err": float(err.max()), "mean_err": float(err.mean()),
                         "ve_bf_max_diff": float(np.abs(ve - bf).max()), "t_bf": round(t_bf, 4), "t_ve": round(t_ve, 4)})
        me = [r["max_err"] for r in rows]
        results[m["name"]] = {"h_max": m["h_max"], "subgraphs": rows, "summary": {"max_err_mean": float(np.mean(me)), "max_err_max": float(np.max(me)), "mean_err_mean": float(np.mean([r["mean_err"] for r in rows])),
                              "corr_max_err_cycles": float(np.corrcoef(me, [r["cycles"] for r in rows])[0, 1]) if np.std(me) > 0 else None,
                              "corr_max_err_width": float(np.corrcoef(me, [r["induced_width"] for r in rows])[0, 1]) if np.std(me) > 0 else None,
                              "frac_converged": float(np.mean([r["lbp_converged"] for r in rows])), "cycles_range": [min(r["cycles"] for r in rows), max(r["cycles"] for r in rows)],
                              "width_range": [min(r["induced_width"] for r in rows), max(r["induced_width"] for r in rows)]}}
        log(f"E5 {m['name']} h={m['h_max']}: max_err mean {np.mean(me):.3g} max {np.max(me):.3g}; cycles {results[m['name']]['summary']['cycles_range']} width {results[m['name']]['summary']['width_range']}")
    payload = base_payload(ctx, "E5"); payload.update(graph_summary_=graph_summary(ctx, wg), refused_width_over_max=refused, attempts=attempts, by_method=results)
    write("E5", payload)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 4))
    for (name, r), mk in zip(results.items(), ("o", "^")):
        s = r["subgraphs"]
        ax.scatter([x["cycles"] for x in s], [x["max_err"] for x in s], marker=mk, label=f"{LABELS.get(name, name)}, h_max={r['h_max']}", alpha=0.7)
    ax.set_xlabel("cycles (edges - nodes + 1)"); ax.set_ylabel("max |LBP - exact|"); ax.set_yscale("symlog", linthresh=1e-6); ax.set_title("ICIJ E5: LBP error on 12-16 node subgraphs")
    ax.legend(fontsize=8); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(FIG / "icij_E5_approximation.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------------------
# E7 and viewer
# ---------------------------------------------------------------------------

def node_names(ids) -> dict:
    """ICIJ node id -> name, read from the node CSVs on demand."""
    import pandas as pd
    from corroborate.testbeds.icij import NODE_FILES, RAW_DIR
    want = set(int(i) for i in ids); out = {}
    for fname in NODE_FILES.values():
        for chunk in pd.read_csv(RAW_DIR / fname, usecols=["node_id", "name"], dtype={"node_id": "int64", "name": "string"}, chunksize=200_000):
            m = chunk["node_id"].isin(want)
            for i, nm in zip(chunk.loc[m, "node_id"], chunk.loc[m, "name"]):
                out[int(i)] = None if nm is pd.NA else str(nm)
    return out


def edge_details(ctx: Context, pairs) -> dict:
    """(id_a, id_b) -> list of (rel_type, link, start_date) from the raw relationships file."""
    import pandas as pd
    from corroborate.testbeds.icij import RAW_DIR
    want = {tuple(sorted(p)) for p in pairs}
    ids = {i for p in want for i in p}
    out = {}
    for chunk in pd.read_csv(RAW_DIR / "relationships.csv", usecols=["node_id_start", "node_id_end", "rel_type", "link", "start_date"], dtype=str, chunksize=500_000):
        a = chunk["node_id_start"].astype("int64"); b = chunk["node_id_end"].astype("int64")
        m = a.isin(ids) & b.isin(ids)
        for x, y, rt, lk, sd in zip(a[m], b[m], chunk.loc[m, "rel_type"], chunk.loc[m, "link"], chunk.loc[m, "start_date"]):
            key = tuple(sorted((int(x), int(y))))
            if key in want:
                out.setdefault(key, []).append((rt, None if pd.isna(lk) else lk, None if pd.isna(sd) else sd))
    return out


def display_name(ctx: Context, node_id: int, names: dict) -> str:
    """Privacy rule (CLAUDE.md): a name only for nodes on the sanctions list; every
    other node is shown as its node type and ICIJ id."""
    if node_id in ctx.lab.node_entity:
        nm = names.get(node_id)
        return nm if nm else f"listed node {node_id}"
    loc = int(ctx.g.local(np.array([node_id]))[0])
    return f"{NODE_TYPE_NAME[int(ctx.g.node_type[loc])]} {node_id}"


def best_test_run(ctx: Context) -> tuple[str, int]:
    e1 = json.loads((OUT / "E1" / "results.json").read_text())
    # the uniform scheme is an ablation, not a variant: excluded from the choice
    lbp_names = [m["name"] for m in ctx.cfg["methods"] if m["kind"] == "lbp" and m["scheme"] != "uniform"]
    split = "test" if "summary_test" in e1 else "dev"
    best = max(lbp_names, key=lambda k: e1[f"summary_{split}"][k]["AP"]["mean"])
    draw = max([r for r in e1["runs"] if r["split"] == split], key=lambda r: r["metrics"][best]["AP"])["draw"]
    return best, draw


def E7(ctx: Context, draws):
    cfg = ctx.cfg
    e = cfg["E7"]
    name, draw = (e["method"], e["draw"]) if e.get("draw") is not None else best_test_run(ctx)
    m = next(x for x in cfg["methods"] if x["name"] == name)
    wg = working_graph(ctx, draw, cfg["seed_fraction"])
    scores, info = score_methods(ctx, wg)
    main = scores[name]
    w_main, _ = weights_for(wg, m["scheme"])
    w_rel, _ = weights_for(wg, "reltype")
    cand = np.ones(wg.n, bool); cand[wg.seeds_local] = False
    cand_idx = np.flatnonzero(cand)
    top = cand_idx[rank_order(main[cand_idx], draw)[: e["top_k"]]]
    v_edges = np.concatenate([wg.ce.pairs, np.stack([np.full(len(wg.seeds_local), wg.n), wg.seeds_local], axis=1)])
    v_w = np.concatenate([w_main, np.ones(len(wg.seeds_local))])
    path_b = main.copy(); path_b[ctx.hub[wg.nodes]] = 0.0  # hubs never intermediates
    v_b = np.concatenate([path_b, [1.0]])
    gid = lambda p: int(ctx.g.node_ids[wg.nodes[p]])
    held = set(wg.split.heldout_entities)
    edge_index = {(int(a), int(b)): k for k, (a, b) in enumerate(wg.ce.pairs)}
    raw_paths = []
    for t in top:
        path, cost, expanded = evidence_path(wg.n + 1, v_edges, v_w, v_b, wg.n, int(t))
        raw_paths.append((int(t), path[1:], cost, expanded))
    all_ids = {gid(p) for _, path, _, _ in raw_paths for p in path} | {gid(t) for t, _, _, _ in raw_paths}
    names = node_names([i for i in all_ids if i in ctx.lab.node_entity])  # privacy rule: names only for listed nodes
    pairs = [(gid(a), gid(b)) for _, path, _, _ in raw_paths for a, b in zip(path, path[1:])]
    details = edge_details(ctx, pairs)
    def status(p):
        ent = ctx.lab.node_entity.get(gid(p))
        if p in set(wg.seeds_local.tolist()):
            return "seed, on sanctions list"
        if ent in held:
            return "held-out, on sanctions list"
        return "not on list"
    paths = []
    for t, path, cost, expanded in raw_paths:
        steps = []
        for a, b in zip(path, path[1:]):
            k = edge_index.get((min(a, b), max(a, b)))
            det = details.get(tuple(sorted((gid(a), gid(b)))), [])
            steps.append({"from": gid(a), "to": gid(b), "weight": float(w_main[k]), "reltype_weight": float(w_rel[k]), "records": int(wg.ce.count[k]),
                          "rel_types": [d[0] for d in det], "links": [d[1] for d in det], "start_dates": [d[2] for d in det]})
        # sentence: "X (not on list) is connected to Y (on sanctions list) through Z (officer_of, dated 2009)"
        tgt, seed = gid(t), gid(path[0]) if path else None
        mids = path[1:-1]
        dn = lambda nid: display_name(ctx, nid, names)
        listed = lambda nid: nid in ctx.lab.node_entity
        def desc(s):
            import re as _re
            rt = sorted(set(s["rel_types"])); yrs = sorted({m.group(0) for d in s["start_dates"] if d for m in [_re.search(r"(19|20)\d\d", d)] if m})
            return ", ".join(rt) + (f", dated {'/'.join(yrs)}" if yrs else ", undated")
        if len(path) == 2:
            sentence = f"{dn(tgt)} ({status(t)}) is connected to {dn(seed)} (on sanctions list, seed) directly ({desc(steps[0])})."
        elif len(path) > 2:
            via = "; ".join(f"{dn(gid(p))} ({status(p)}; {desc(steps[i])} / {desc(steps[i + 1])})" for i, p in enumerate(mids))
            sentence = f"{dn(tgt)} ({status(t)}) is connected to {dn(seed)} (on sanctions list, seed) through {via}."
        else:
            sentence = f"{dn(tgt)} ({status(t)}): no path to a seed."
        two_moderate = len(steps) >= 2 and all(s["reltype_weight"] < 0.8 for s in steps)
        paths.append({"target": tgt, "target_name": names.get(tgt) if listed(tgt) else None, "target_display": dn(tgt), "target_status": status(t), "belief": float(main[t]),
                      "nearest_seed": seed, "seed_name": (names.get(seed) if seed and listed(seed) else None), "seed_display": dn(seed) if seed else None,
                      "cost": cost, "nodes_expanded": expanded, "path": [gid(p) for p in path], "path_beliefs": [float(main[p]) for p in path], "steps": steps,
                      "sentence": sentence, "hops": len(steps), "two_moderate_links_not_one_strong": two_moderate,
                      "n_seed_neighbours": int(sum(1 for a, b in wg.ce.pairs if (a == t and b in set(wg.seeds_local.tolist())) or (b == t and a in set(wg.seeds_local.tolist()))))})
        log(f"E7 {sentence}  [belief {main[t]:.4f}, hops {len(steps)}, cost {cost:.2f}]")
    payload = base_payload(ctx, "E7"); payload.update(method=name, draw=draw, graph_summary_=graph_summary(ctx, wg), paths=paths)
    write("E7", payload)
    fig_E7(payload)
    viewer_export(ctx, wg, scores, info, paths, w_main, name, names)


def fig_E7(p):
    plt = _plt()
    import networkx as nx
    path = next((x for x in p["paths"] if x["hops"] >= 2), p["paths"][0])
    G = nx.Graph()
    for s in path["steps"]:
        G.add_edge(s["from"], s["to"], label=", ".join(sorted(set(s["rel_types"]))) + f"\nw={s['reltype_weight']:.2f}")
    pos = {n: (i, 0) for i, n in enumerate(path["path"])}
    fig, ax = plt.subplots(figsize=(2.2 * len(path["path"]) + 1, 3))
    colors = ["#2a9d8f"] + ["#8ecae6"] * (len(path["path"]) - 2) + ["#e76f51"]
    nx.draw_networkx_nodes(G, pos, nodelist=path["path"], node_color=colors, node_size=1100, ax=ax)
    nx.draw_networkx_labels(G, pos, {n: f"{n}\nb={b:.3f}" for n, b in zip(path["path"], path["path_beliefs"])}, font_size=7, ax=ax)
    nx.draw_networkx_edges(G, pos, ax=ax); nx.draw_networkx_edge_labels(G, pos, nx.get_edge_attributes(G, "label"), font_size=7, ax=ax)
    ax.set_title(f"ICIJ E7 ({p['method']}, draw {p['draw']}): {path['target_status']} target {path['target_display']}, cost {path['cost']:.2f}\n(ids only; names shown only for listed nodes)", fontsize=8); ax.axis("off")
    fig.tight_layout(); fig.savefig(FIG / "icij_E7_path.png", dpi=150); plt.close(fig)


def viewer_export(ctx: Context, wg: WorkingGraph, scores: dict, info: dict, paths: list, w_main: np.ndarray, main_name: str, names: dict):
    cfg = ctx.cfg
    main = scores[main_name]
    seeds = set(wg.seeds_local.tolist()); held = set(wg.split.heldout_entities)
    gid = lambda p: int(ctx.g.node_ids[wg.nodes[p]])
    def status(p):
        if p in seeds:
            return "seed"
        return "held-out positive" if ctx.lab.node_entity.get(gid(p)) in held else "unlabelled"
    order = rank_order(main, wg.draw)
    keep = list(dict.fromkeys([int(i) for i in order[:2000]] + [i for i in range(wg.n) if i in seeds or status(i) == "held-out positive"]))
    # True ranks (additive keys, docs/notes.md section 5). Candidates are the non-seed
    # nodes of the working graph; one scope, "all", since this testbed has no person scope.
    # Each rank is the [lo, hi] range of the node's tied block; null for a seed node.
    # Ranks are per node; the paper's metrics are per canonical entity.
    not_seed = np.ones(wg.n, bool); not_seed[wg.seeds_local] = False
    ranges = {m: tie_rank_ranges(s, not_seed) for m, s in scores.items()}
    def row_ranks(i):
        return {m: {"all": ([int(ranges[m][0][i]), int(ranges[m][1][i])] if not_seed[i] else None)} for m in scores}
    # Direct links to seed nodes (additive key `seed_links`, docs/notes.md section 5): for each
    # exported row, every working-graph edge that joins it to a seed node. Seed nodes are on
    # the sanctions list, so under the privacy rule their names may be shown. The collapsed
    # edge keeps no direction, so a link says which relationship types join the two nodes,
    # not which of them is the officer. Our choice: "strongest" is the link with the largest
    # weight under the file's method (ties broken by more records, then smaller seed id).
    is_seed = np.zeros(wg.n, bool); is_seed[wg.seeds_local] = True
    keepset = set(keep)
    by_node: dict = {}
    for k, (a, b) in enumerate(wg.ce.pairs):
        a, b = int(a), int(b)
        if is_seed[b] and a in keepset:
            by_node.setdefault(a, []).append((b, k))
        if is_seed[a] and b in keepset:
            by_node.setdefault(b, []).append((a, k))
    def edge_types(k):
        return [rt for j, rt in enumerate(wg.ce.rel_types) if (int(wg.ce.reltype_mask[k]) >> j) & 1]
    def seed_links(i):
        links = by_node.get(i, [])
        rel_types: dict = {}
        for _, k in links:
            for rt in edge_types(k):
                rel_types[rt] = rel_types.get(rt, 0) + 1
        strongest = None
        if links:
            sd, k = max(links, key=lambda t: (float(w_main[t[1]]), int(wg.ce.count[t[1]]), -gid(t[0])))
            strongest = {"seed": gid(sd), "seed_name": names.get(gid(sd)) if gid(sd) in ctx.lab.node_entity else None,
                         "seed_display": display_name(ctx, gid(sd), names), "records": int(wg.ce.count[k]), "weight": float(w_main[k]), "rel_types": edge_types(k)}
        return {"n_seeds_direct": len({ctx.lab.node_entity.get(gid(sd)) for sd, _ in links}), "n_seed_nodes_direct": len({sd for sd, _ in links}),
                "records": int(sum(int(wg.ce.count[k]) for _, k in links)), "rel_types": rel_types, "strongest": strongest,
                "n_seeds_two_hop": int(scores["two_hop_count"][i]) if "two_hop_count" in scores else None}
    # Every direct link of a row to a seed node (additive row key `direct_links`, docs/notes.md
    # section 5), most records first, then smaller seed id. A seed node is on the sanctions
    # list, so its name may be shown (privacy rule). `entity` is the seed's canonical entity:
    # one listed entity can be several seed nodes. No weight, no direction (the collapsed
    # edge keeps none).
    def direct_links(i):
        out = [{"seed": gid(sd), "seed_name": names.get(gid(sd)) if gid(sd) in ctx.lab.node_entity else None,
                "seed_display": display_name(ctx, gid(sd), names), "entity": ctx.lab.node_entity.get(gid(sd)),
                "records": int(wg.ce.count[k]), "rel_types": edge_types(k)} for sd, k in by_node.get(i, [])]
        return sorted(out, key=lambda d: (-d["records"], d["seed"]))
    rows = [{"rank": r + 1, "node": gid(i), "name": names.get(gid(i)) if gid(i) in ctx.lab.node_entity else None, "display": display_name(ctx, gid(i), names),
             "type": NODE_TYPE_NAME[int(ctx.g.node_type[wg.nodes[i]])], "status": status(i),
             "entity": ctx.lab.node_entity.get(gid(i)), "scores": {m: float(s[i]) for m, s in scores.items()}, "ranks": row_ranks(i), "seed_links": seed_links(i), "direct_links": direct_links(i)} for r, i in enumerate(keep)]
    pn = {n for p in paths for n in p["path"]}
    pos_local = {gid(i): i for i in range(wg.n) if gid(i) in pn}
    sub_edges = [{"source": gid(a), "target": gid(b), "weight": float(w_main[k]), "records": int(wg.ce.count[k]),
                  "rel_types": [rt for rt in wg.ce.rel_types if (int(wg.ce.reltype_mask[k]) >> wg.ce.rel_types.index(rt)) & 1]}
                 for k, (a, b) in enumerate(wg.ce.pairs) if gid(a) in pn and gid(b) in pn]
    # Story subgraph (additive top-level key `story_subgraph`, docs/notes.md section 5): the
    # seed nodes and the first 25 picks under the file's method, with every working-graph
    # edge among them. "First 25 picks" are the first 25 non-seed nodes in the experiment's
    # rank order. They are nodes; the paper's P@25 is over canonical entities. A name is
    # exported only for a node on the sanctions list, exactly as in `ranked`.
    picks = [int(i) for i in order if not_seed[i]][:25]
    story_local = sorted(seeds) + picks
    story_set = set(story_local)
    story_edges = [{"source": gid(a), "target": gid(b), "weight": float(w_main[k]), "records": int(wg.ce.count[k]), "rel_types": edge_types(k)}
                   for k, (a, b) in enumerate(wg.ce.pairs) if int(a) in story_set and int(b) in story_set]
    story = {"scope": "all", "picks": [gid(i) for i in picks],
             "nodes": [{"node": gid(i), "name": names.get(gid(i)) if gid(i) in ctx.lab.node_entity else None, "display": display_name(ctx, gid(i), names),
                        "type": NODE_TYPE_NAME[int(ctx.g.node_type[wg.nodes[i]])], "status": status(i), "entity": ctx.lab.node_entity.get(gid(i))} for i in story_local],
             "edges": story_edges}
    viewer = {"testbed": "icij", "draw": wg.draw, "method": main_name, "config": cfg, "graph": graph_summary(ctx, wg), "ranked": rows,
              "path_subgraph": {"nodes": [{"node": n, "name": names.get(n) if n in ctx.lab.node_entity else None, "display": display_name(ctx, n, names), "belief": float(main[pos_local[n]]), "type": NODE_TYPE_NAME[int(ctx.g.node_type[wg.nodes[pos_local[n]]])],
                                           "status": status(pos_local[n])} for n in sorted(pn)], "edges": sub_edges, "paths": paths},
              "residuals": {k: v["residuals"] for k, v in info.items()},
              "n_candidates": {"all": int(not_seed.sum())}, "n_heldout_entities": len(wg.split.heldout_entities), "story_subgraph": story}
    p = OUT / "E1" / "viewer.json"; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(viewer))
    log(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")


# ---------------------------------------------------------------------------
# E6: noise injection (optional)
# ---------------------------------------------------------------------------

def add_noise(wg: WorkingGraph, level: float, rng: np.random.Generator) -> tuple[CollapsedEdges, dict]:
    """Add level * E random node-node edges to the working graph, one record each,
    rel_type drawn from the empirical rel_type distribution of the graph's edges,
    undated, source copied from a random existing edge. Existing pairs are skipped."""
    ce = wg.ce
    m = int(round(level * len(ce)))
    if m == 0:
        return ce, {"added": 0, "requested": 0}
    a = rng.integers(wg.n, size=m); b = rng.integers(wg.n, size=m)
    keep = a != b
    lo, hi = np.minimum(a[keep], b[keep]), np.maximum(a[keep], b[keep])
    key = lo.astype(np.int64) * wg.n + hi
    existing = ce.pairs[:, 0].astype(np.int64) * wg.n + ce.pairs[:, 1]
    key, idx = np.unique(key, return_index=True)
    novel = ~np.isin(key, existing)
    lo, hi = lo[idx][novel], hi[idx][novel]
    k = len(lo)
    # empirical rel_type distribution: one draw per edge, over the single rel_types present
    rt_codes = np.flatnonzero(np.bincount(np.log2(ce.reltype_mask & -ce.reltype_mask).astype(np.int64), minlength=len(ce.rel_types)))
    rt_counts = np.array([int(np.sum((ce.reltype_mask >> c) & 1)) for c in rt_codes], dtype=float)
    chan = rng.choice(rt_codes, size=k, p=rt_counts / rt_counts.sum())
    src_codes = rng.choice(ce.source_mask, size=k)
    new = CollapsedEdges(pairs=np.concatenate([ce.pairs, np.stack([lo, hi], axis=1)]), count=np.concatenate([ce.count, np.ones(k, dtype=np.int64)]),
                         reltype_mask=np.concatenate([ce.reltype_mask, (1 << chan.astype(np.int64))]), has_start_date=np.concatenate([ce.has_start_date, np.zeros(k, bool)]),
                         source_mask=np.concatenate([ce.source_mask, src_codes]), rel_types=ce.rel_types, sources=ce.sources, self_loops_dropped=ce.self_loops_dropped)
    order = np.lexsort((new.pairs[:, 1], new.pairs[:, 0]))
    for f in ("pairs", "count", "reltype_mask", "has_start_date", "source_mask"):
        setattr(new, f, getattr(new, f)[order])
    return new, {"added": int(k), "requested": m, "rel_type_distribution": {ce.rel_types[int(c)]: float(x / rt_counts.sum()) for c, x in zip(rt_codes, rt_counts)}}


def E6(ctx: Context, draws):
    cfg = ctx.cfg
    names = cfg["E6"]["methods"]
    test_draws = cfg["E6"].get("draws", cfg["test_draws"])
    out = {}
    for level in cfg["E6"]["noise_levels"]:
        per = []
        for d in test_draws:
            wg = working_graph(ctx, d, cfg["seed_fraction"])
            ce, ninfo = add_noise(wg, level, np.random.default_rng([1000 + d, 0]))
            scores, info = score_methods(ctx, wg, method_names=names, ce=ce)
            met = evaluate(ctx, wg, scores, tie_seed=d)
            per.append({"draw": d, "noise": ninfo, "n_edges": int(len(ce)), "metrics": met, "lbp": {k: {kk: vv for kk, vv in v.items() if kk != "residuals"} for k, v in info.items()}})
            log(f"E6 level={level} draw {d}: edges {len(ce)} " + " ".join(f"{k}={met[k]['AP']:.3f}" for k in scores))
        out[str(level)] = {"runs": per, "draws": list(test_draws), "summary": aggregate([x["metrics"] for x in per])}
    payload = base_payload(ctx, "E6"); payload["by_level"] = out
    write("E6", payload)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    lv = sorted(out, key=float)
    for m in names:
        ax.errorbar([float(l) for l in lv], [out[l]["summary"][m]["AP"]["mean"] for l in lv], yerr=[out[l]["summary"][m]["AP"]["sd"] for l in lv], marker="o", capsize=2,
                    label=LABELS.get(m, m), color=COLORS.get(m), ls="-" if m.startswith("lbp") else "--")
    ax.set_xlabel("random edges added, fraction of working-graph edges"); ax.set_ylabel("AP over held-out entities")
    ax.set_title(f"ICIJ E6: noise injection, mean over {len(test_draws)} test draws {list(test_draws)}", fontsize=9)
    ax.legend(fontsize=7); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(FIG / "icij_E6_noise.png", dpi=150); plt.close(fig)


EXPERIMENTS = {"SCAN": SCAN, "TRIV": TRIV, "E1": E1, "E2": E2, "E5": E5, "E6": E6, "E7": E7}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments", nargs="+", choices=list(EXPERIMENTS))
    ap.add_argument("--config", default=str(ROOT / "experiments" / "configs" / "icij.json"))
    ap.add_argument("--draws", type=int, default=None)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--override", action="append", default=[])
    args = ap.parse_args()
    cfg = json.loads(pathlib.Path(args.config).read_text())
    for ov in args.override:
        k, v = ov.split("=", 1); d = cfg; parts = k.split(".")
        for part in parts[:-1]:
            d = d[part]
        d[parts[-1]] = json.loads(v)
    SUFFIX = args.suffix
    draws = cfg["draws"] if args.draws is None else cfg["draws"][: args.draws]
    ctx = Context(cfg)
    log("context:", {k: v for k, v in ctx.summary().items() if k != "edge_filters"})
    for name in args.experiments:
        log(f"=== {name} ===")
        EXPERIMENTS[name](ctx, draws)
    log("done")
