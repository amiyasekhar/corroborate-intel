"""Testbed 1 experiments (VAST 2020 MC1). Driven by experiments/configs/vast2020.json.

Usage:
    python experiments/run_vast2020.py E1 [E2 ...] [--config PATH] [--draws N] [--tag NAME]

Each experiment writes results/vast2020/<E>/results.json with the config
embedded, the seeds, metrics per method, neighbourhood size, cap, positives
dropped by the cap, and per-sweep LBP residuals. Figures go to docs/figures/.
E7 also writes results/vast2020/E1/viewer.json.

Working graphs are built once per (draw, seed fraction, cap, hops) and cached
under data/interim/vast2020/work/.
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

from corroborate.baselines import max_direct_edge, neighborhood_count, sum_direct_edges, weighted_shortest_path
from corroborate.exact import brute_force_marginals, min_degree_order, variable_elimination_marginals
from corroborate.lbp import run_lbp
from corroborate.metrics import average_precision, precision_at_k, rank_order, recall_at_k, tie_rank_ranges
from corroborate.model import build_mrf
from corroborate.paths import evidence_path
from corroborate.testbeds.vast2020 import (
    ETYPE_NAMES, NODE_TYPE_NAMES, PERSON, WEIGHT_SCHEMES, CollapsedEdges, build_adjacency, build_evidence_adjacency,
    collapse, extract_neighborhood, labels, load_edges, make_split, subgraph_records,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "vast2020"
FIG = ROOT / "docs" / "figures"
WORK = ROOT / "data" / "interim" / "vast2020" / "work"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


# ---------------------------------------------------------------------------
# Context: the full graph, loaded once
# ---------------------------------------------------------------------------

class Context:
    """The full graph. The adjacency (about 2 GB) is loaded only when a working
    graph has to be built; degrees come from the cached CSR indptr files."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.edges = load_edges()
        self.node_min, node_max = self.edges.node_range()
        self.n_ids = node_max - self.node_min + 1
        self.ntype = np.load(self.edges.interim_dir / "node_types.npy")
        self.no_expand = np.isin(self.ntype, cfg["no_expand_types"])
        self.lab = labels()
        self._adj = None
        d = self.edges.interim_dir
        if not (d / "csr_all" / "indptr.npy").exists():
            build_adjacency(self.edges)
        if not (d / "csr_e01" / "indptr.npy").exists():
            build_adjacency(self.edges, etypes=[0, 1])
        self.deg_all = np.diff(np.load(d / "csr_all" / "indptr.npy"))
        self.deg_pe = np.diff(np.load(d / "csr_e01" / "indptr.npy"))

    @property
    def adj(self):
        if self._adj is None:
            self._adj = build_adjacency(self.edges)
        return self._adj

    @property
    def adj_evidence(self):
        if getattr(self, "_adj_ev", None) is None:
            self._adj_ev = build_evidence_adjacency(self.edges, k_min=self.cfg.get("evidence_k_min", 3))
        return self._adj_ev


def load_context(cfg: dict) -> Context:
    return Context(cfg)


# ---------------------------------------------------------------------------
# Working graph
# ---------------------------------------------------------------------------

@dataclass
class WorkingGraph:
    draw: int
    seed_fraction: float
    nodes: np.ndarray          # global ids, sorted
    hop: np.ndarray
    seeds: np.ndarray          # global ids
    seeds_local: np.ndarray
    ce: CollapsedEdges
    local_edges: np.ndarray    # (E, 2) local indices
    ntype_local: np.ndarray
    heldout_person: np.ndarray       # global ids, all held-out person positives
    heldout_all: np.ndarray          # global ids, all held-out positives
    dropped: dict
    n_uncapped_hop1: int
    mode: str = "hop1"

    @property
    def n(self) -> int:
        return len(self.nodes)

    def local(self, ids) -> np.ndarray:
        return np.searchsorted(self.nodes, ids)

    def is_person(self) -> np.ndarray:
        return self.ntype_local == PERSON


def working_graph(ctx: Context, draw: int, seed_fraction: float, cap: int | None = None, hops: int | None = None, mode: str = "hop1") -> WorkingGraph:
    """mode 'hop1': breadth-first in the full graph (the cap hits at hop 1).
    mode 'evidence': sparsify-then-expand, breadth-first in the evidence graph
    (pairs with >= k_min records or 2+ channels), then all records among the
    chosen nodes are collapsed as usual."""
    cfg = ctx.cfg
    cap = cfg["max_nodes"] if cap is None else cap
    hops = cfg["hops"] if hops is None else hops
    WORK.mkdir(parents=True, exist_ok=True)
    tag = "" if mode == "hop1" else f"_{mode}k{cfg.get('evidence_k_min', 3)}"
    path = WORK / f"d{draw}_f{seed_fraction}_c{cap}_h{hops}{tag}.npz"
    rng = np.random.default_rng(draw)
    split = make_split(ctx.lab, seed_fraction, rng)
    heldout_person = np.setdiff1d(ctx.lab.of_type([PERSON]), split.seeds)
    if path.exists():
        z = np.load(path, allow_pickle=True)
        ce = CollapsedEdges(pairs=z["pairs"], count=z["count"], count_by_etype=z["count_by_etype"], n_channels=z["n_channels"],
                            t_min=z["t_min"], t_max=z["t_max"], weight_sum=z["weight_sum"], self_loops_dropped=int(z["self_loops"]))
        nodes, hop, dropped, n_hop1 = z["nodes"], z["hop"], json.loads(str(z["dropped"])), int(z["n_hop1"])
    else:
        adj = ctx.adj if mode == "hop1" else ctx.adj_evidence
        nb = extract_neighborhood(adj, split.seeds, hops=hops, max_nodes=cap, rng=np.random.default_rng(draw), no_expand=ctx.no_expand)
        nb1 = extract_neighborhood(adj, split.seeds, hops=1, no_expand=ctx.no_expand)
        recs = subgraph_records(ctx.edges, nb.nodes, ctx.node_min, ctx.n_ids)
        ce = collapse(recs["src"], recs["dst"], recs["etype"], recs["time"], recs["weight"])
        nodes, hop, dropped, n_hop1 = nb.nodes, nb.hop, nb.dropped, len(nb1)
        np.savez(path, pairs=ce.pairs, count=ce.count, count_by_etype=ce.count_by_etype, n_channels=ce.n_channels,
                 t_min=ce.t_min, t_max=ce.t_max, weight_sum=ce.weight_sum, self_loops=ce.self_loops_dropped,
                 nodes=nodes, hop=hop, dropped=json.dumps(dropped), n_hop1=n_hop1)
    local_edges = np.searchsorted(nodes, ce.pairs)
    return WorkingGraph(draw=draw, seed_fraction=seed_fraction, nodes=nodes, hop=hop, seeds=split.seeds,
                        seeds_local=np.searchsorted(nodes, split.seeds), ce=ce, local_edges=local_edges,
                        ntype_local=ctx.ntype[nodes - ctx.node_min], heldout_person=heldout_person,
                        heldout_all=split.heldout, dropped=dropped, n_uncapped_hop1=n_hop1, mode=mode)


def graph_summary(wg: WorkingGraph) -> dict:
    in_graph_p = np.intersect1d(wg.heldout_person, wg.nodes)
    in_graph_a = np.intersect1d(wg.heldout_all, wg.nodes)
    return {
        "draw": wg.draw, "mode": wg.mode, "seed_fraction": wg.seed_fraction, "n_seeds": int(len(wg.seeds)), "seeds": wg.seeds.tolist(),
        "n_nodes": int(wg.n), "n_edges": int(len(wg.ce)), "n_persons": int(wg.is_person().sum()),
        "n_uncapped_hop1": wg.n_uncapped_hop1, "dropped_by_cap": wg.dropped,
        "heldout_person_total": int(len(wg.heldout_person)), "heldout_person_in_graph": int(len(in_graph_p)),
        "heldout_person_dropped": int(len(wg.heldout_person) - len(in_graph_p)),
        "heldout_person_retained_fraction": float(len(in_graph_p) / max(len(wg.heldout_person), 1)),
        "hop_counts": {str(int(h)): int((wg.hop == h).sum()) for h in np.unique(wg.hop)},
        "heldout_all_total": int(len(wg.heldout_all)), "heldout_all_in_graph": int(len(in_graph_a)),
        "self_loops_dropped": wg.ce.self_loops_dropped,
    }


# ---------------------------------------------------------------------------
# Methods and metrics
# ---------------------------------------------------------------------------

def pseudo_negatives(ctx: Context, wg: WorkingGraph) -> tuple[np.ndarray, dict]:
    """n random non-seed persons clamped to 0.001, n = number of seeds, drawn
    with the draw's rng (stream 7). Any that is actually a held-out positive is
    counted and reported, never corrected (the method does not know labels)."""
    rng = np.random.default_rng([wg.draw, 7])
    cand = np.flatnonzero(wg.is_person())
    cand = cand[~np.isin(cand, wg.seeds_local)]
    neg = np.sort(rng.choice(cand, size=len(wg.seeds_local), replace=False))
    held = set(wg.local(np.intersect1d(wg.heldout_all, wg.nodes)).tolist())
    hit = int(sum(int(v) in held for v in neg))
    return neg, {"n_pseudo_negatives": int(len(neg)), "pseudo_negatives_that_are_heldout_positives": hit}


def run_lbp_on(ctx: Context, wg: WorkingGraph, scheme: str, prior=None, h_max=None, damping=None, max_iter=None, tol=None,
               ce=None, local_edges=None, pseudo_neg: bool = False):
    cfg = ctx.cfg
    ce = wg.ce if ce is None else ce
    local_edges = wg.local_edges if local_edges is None else local_edges
    kw = {"k_min": cfg.get("evidence_k_min", 3)} if scheme.startswith("evidence") else {}
    w, consts = WEIGHT_SCHEMES[scheme](ce, **kw)
    h = cfg["h_max"] if h_max is None else h_max
    seeds_neg, neg_info = (pseudo_negatives(ctx, wg) if pseudo_neg else (np.empty(0, dtype=np.int64), {}))
    mrf = build_mrf(wg.n, local_edges, w, cfg["prior"] if prior is None else prior, seeds_pos=wg.seeds_local, seeds_neg=seeds_neg, h_max=h)
    t = time.time()
    res = run_lbp(mrf, damping=cfg["damping"] if damping is None else damping,
                  max_iter=cfg["max_iter"] if max_iter is None else max_iter, tol=cfg["tol"] if tol is None else tol)
    wdeg = np.bincount(local_edges.ravel(), weights=np.concatenate([w, w]), minlength=wg.n)
    persons = wg.is_person()
    info = {"converged": res.converged, "iterations": res.iterations, "residuals": [float(r) for r in res.residuals],
            "seconds": round(time.time() - t, 2), "weights": consts, "h_max": h, "prior": cfg["prior"] if prior is None else prior,
            "coupling_ratio_2h_mean_weighted_degree": float(2 * h * wdeg[persons].mean()),
            "mean_effective_weight": float(w.mean()), "effective_mean_degree": float(np.bincount(local_edges[w > 0].ravel(), minlength=wg.n)[persons].mean()),
            "median_belief_unlabelled": float(np.median(res.p1[persons & ~np.isin(np.arange(wg.n), wg.seeds_local)])), **neg_info}
    return res.p1, info, w


def score_methods(ctx: Context, graphs: dict, noise=None, method_names=None) -> tuple[dict, dict, dict]:
    """Run every method in cfg['methods'] on its graph ('hop1' or 'evidence').
    graphs: mode -> WorkingGraph. noise: optional (level, rng) applied to each graph.
    Returns scores[name], info[name], and the (ce, local_edges) per mode used."""
    cfg = ctx.cfg
    data = {}
    for mode, wg in graphs.items():
        if noise is not None:
            ce, le, ninfo = add_noise(wg, noise[0], np.random.default_rng([noise[1], 0 if mode == "hop1" else 1]))
        else:
            ce, le, ninfo = wg.ce, wg.local_edges, {"added": 0}
        data[mode] = (ce, le, ninfo)
    scores, info = {}, {}
    cache_w = {}
    for m in cfg["methods"]:
        if method_names is not None and m["name"] not in method_names:
            continue
        mode = m.get("graph", "hop1")
        wg = graphs[mode]
        ce, le, _ = data[mode]
        kind = m["kind"]
        if kind == "lbp":
            p1, inf, w = run_lbp_on(ctx, wg, m["scheme"], h_max=m["h_max"], ce=ce, local_edges=le, pseudo_neg=m.get("pseudo_neg", False))
            scores[m["name"]], info[m["name"]] = p1, inf
            continue
        key = (mode, m.get("scheme", "channel_multi"))
        if key not in cache_w:
            kw = {"k_min": cfg.get("evidence_k_min", 3)} if key[1].startswith("evidence") else {}
            cache_w[key] = WEIGHT_SCHEMES[key[1]](ce, **kw)[0]
        w = cache_w[key]
        if kind == "shortest_path":
            scores[m["name"]] = weighted_shortest_path(wg.n, le, w, wg.seeds_local)
        elif kind == "max_direct_edge":
            scores[m["name"]] = max_direct_edge(wg.n, le, w, wg.seeds_local)
        elif kind == "sum_direct_edges":
            scores[m["name"]] = sum_direct_edges(wg.n, le, w, wg.seeds_local)
        elif kind == "two_hop_count":
            scores[m["name"]] = neighborhood_count(wg.n, le, wg.seeds_local, hops=2)
        elif kind == "degree":
            scores[m["name"]] = ctx.deg_all[wg.nodes - ctx.node_min].astype(np.float64)
        else:
            raise ValueError(kind)
    return scores, info, data


def method_mode(ctx: Context, name: str) -> str:
    return next(m.get("graph", "hop1") for m in ctx.cfg["methods"] if m["name"] == name)


def evaluate(ctx: Context, wg: WorkingGraph, scores: dict, tie_seed: int) -> dict:
    """Primary: candidates = non-seed persons, positives = held-out persons.
    Secondary: candidates = all non-seed nodes, positives = all held-out.
    Restricted: candidates = non-seed persons with at least one call or email."""
    cfg = ctx.cfg
    not_seed = np.ones(wg.n, dtype=bool)
    not_seed[wg.seeds_local] = False
    pos_p = np.zeros(wg.n, dtype=bool); pos_p[wg.local(np.intersect1d(wg.heldout_person, wg.nodes))] = True
    pos_a = np.zeros(wg.n, dtype=bool); pos_a[wg.local(np.intersect1d(wg.heldout_all, wg.nodes))] = True
    pe = ctx.deg_pe[wg.nodes - ctx.node_min] > 0
    sets = {
        "primary_person": (not_seed & wg.is_person(), pos_p, len(wg.heldout_person)),
        "secondary_all": (not_seed, pos_a, len(wg.heldout_all)),
        "restricted_phone_email": (not_seed & wg.is_person() & pe, pos_p, len(wg.heldout_person)),
    }
    out = {}
    for name, (cand, pos, n_full) in sets.items():
        out[name] = {"n_candidates": int(cand.sum()), "n_positives_in_candidates": int((pos & cand).sum()), "n_positives_full": int(n_full)}
        for m, s in scores.items():
            sc, lb = s[cand], pos[cand]
            n_in = int(lb.sum())
            d = {"AP": average_precision(sc, lb, seed=tie_seed)}
            for k in cfg["precision_at"]:
                d[f"P@{k}"] = precision_at_k(sc, lb, k, seed=tie_seed)
            for k in cfg["recall_at"]:
                r = recall_at_k(sc, lb, k, seed=tie_seed)
                d[f"R@{k}"] = r                                   # denominator: retained positives
                d[f"R@{k}_full"] = (r * n_in / n_full) if n_full else float("nan")  # denominator: all held-out
            out[name][m] = d
    return out


def evaluate_all(ctx: Context, graphs: dict, scores: dict, tie_seed: int) -> dict:
    """Evaluate each method on the graph it ran on; merge into set -> method -> metrics."""
    out = {}
    for mode, wg in graphs.items():
        sub = {k: v for k, v in scores.items() if method_mode(ctx, k) == mode}
        if not sub:
            continue
        met = evaluate(ctx, wg, sub, tie_seed)
        for setname, d in met.items():
            out.setdefault(setname, {})
            for k, v in d.items():
                if isinstance(v, dict):
                    out[setname][k] = v
                else:
                    out[setname].setdefault(k, v)  # counts from the hop1 graph (first)
    return out


def pr_curve(scores, labels_, tie_seed, grid):
    """Interpolated precision at recall levels in `grid` (max precision at recall >= r)."""
    order = rank_order(scores, tie_seed)
    hits = labels_[order]
    npos = hits.sum()
    if npos == 0:
        return [float("nan")] * len(grid)
    cum = np.cumsum(hits)
    prec = cum / np.arange(1, len(hits) + 1)
    rec = cum / npos
    out = []
    for r in grid:
        m = rec >= r
        out.append(float(prec[m].max()) if m.any() else 0.0)
    return out


def mean_std(values: list[dict]) -> dict:
    """Mean and std over a list of metric dicts with the same keys."""
    keys = values[0].keys()
    n = len(values)
    return {k: {"mean": float(np.nanmean([v[k] for v in values])),
                "std": float(np.nanstd([v[k] for v in values], ddof=1)) if n > 1 else float("nan")} for k in keys}


def aggregate_metrics(per_draw: list[dict]) -> dict:
    out = {}
    for setname in per_draw[0]:
        out[setname] = {}
        for m in per_draw[0][setname]:
            if isinstance(per_draw[0][setname][m], dict):
                out[setname][m] = mean_std([d[setname][m] for d in per_draw])
            else:
                out[setname][m] = {"mean": float(np.mean([d[setname][m] for d in per_draw]))}
    return out


SUFFIX = ""


def write(name: str, payload: dict):
    d = OUT / (name + SUFFIX)
    d.mkdir(parents=True, exist_ok=True)
    (d / "results.json").write_text(json.dumps(payload, indent=1))
    log(f"wrote {d / 'results.json'}")


def base_payload(ctx: Context, exp: str) -> dict:
    return {"experiment": exp, "testbed": "vast2020", "config": ctx.cfg, "run_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "labels_meta": ctx.lab.meta}


# ---------------------------------------------------------------------------
# E1
# ---------------------------------------------------------------------------

def graphs_for(ctx: Context, d: int, frac: float, method_names=None) -> dict:
    modes = {m.get("graph", "hop1") for m in ctx.cfg["methods"] if method_names is None or m["name"] in method_names}
    return {mode: working_graph(ctx, d, frac, mode=mode) for mode in sorted(modes)}


def E1(ctx: Context, draws):
    cfg = ctx.cfg
    grid = [round(x, 2) for x in np.arange(0.05, 1.0001, 0.05)]
    runs = []
    for d in draws:
        graphs = graphs_for(ctx, d, cfg["seed_fraction"])
        scores, info, _ = score_methods(ctx, graphs)
        met = evaluate_all(ctx, graphs, scores, tie_seed=d)
        pr = {}
        for name, s in scores.items():
            wg = graphs[method_mode(ctx, name)]
            not_seed = np.ones(wg.n, bool); not_seed[wg.seeds_local] = False
            cand = not_seed & wg.is_person()
            pos = np.zeros(wg.n, bool); pos[wg.local(np.intersect1d(wg.heldout_person, wg.nodes))] = True
            pr[name] = pr_curve(s[cand], pos[cand], d, grid)
        runs.append({"draw": d, "split": "dev" if d in cfg["dev_draws"] else "test", "graphs": {m: graph_summary(g) for m, g in graphs.items()},
                     "lbp": info, "metrics": met, "pr_curve": pr})
        pp = met["primary_person"]
        log(f"E1 draw {d} ({runs[-1]['split']}): " + " ".join(f"{k}={pp[k]['AP']:.3f}" for k in scores) +
            f" | retained hop1 {graphs['hop1'].n and runs[-1]['graphs']['hop1']['heldout_person_in_graph']}/{len(graphs['hop1'].heldout_person)}" +
            (f", evidence {runs[-1]['graphs']['evidence']['heldout_person_in_graph']}" if "evidence" in graphs else ""))
    payload = base_payload(ctx, "E1")
    finalize_E1(payload, runs, grid)
    write("E1", payload)
    fig_E1(payload)


def finalize_E1(payload: dict, runs: list, grid: list):
    payload["runs"] = runs
    for split in ("dev", "test"):
        rs = [r for r in runs if r["split"] == split]
        if rs:
            payload[f"summary_{split}"] = aggregate_metrics([r["metrics"] for r in rs])
            payload[f"pr_mean_{split}"] = {m: np.nanmean([r["pr_curve"][m] for r in rs], axis=0).tolist() for m in rs[0]["pr_curve"]}
            payload[f"retention_{split}"] = {mode: [r["graphs"][mode]["heldout_person_retained_fraction"] for r in rs] for mode in rs[0]["graphs"]}
            payload[f"coupling_{split}"] = {k: float(np.mean([r["lbp"][k]["coupling_ratio_2h_mean_weighted_degree"] for r in rs])) for k in rs[0]["lbp"]}
            payload[f"pseudo_neg_hits_{split}"] = {k: [r["lbp"][k].get("pseudo_negatives_that_are_heldout_positives") for r in rs] for k in rs[0]["lbp"] if "n_pseudo_negatives" in rs[0]["lbp"][k]}
    payload["pr_grid"] = grid


# ---------------------------------------------------------------------------
# E2
# ---------------------------------------------------------------------------

def E2(ctx: Context, draws):
    cfg = ctx.cfg
    draws = cfg["E2"].get("draws", draws)
    names = cfg["E2"].get("methods")
    out = {}
    for f in cfg["E2"]["seed_fractions"]:
        per = []
        for d in draws:
            graphs = graphs_for(ctx, d, f, names)
            scores, info, _ = score_methods(ctx, graphs, method_names=names)
            met = evaluate_all(ctx, graphs, scores, tie_seed=d)
            per.append({"draw": d, "graphs": {m: graph_summary(g) for m, g in graphs.items()}, "metrics": met,
                        "lbp": {k: {kk: vv for kk, vv in v.items() if kk != "residuals"} for k, v in info.items()}})
            log(f"E2 f={f} draw {d}: seeds={len(graphs['hop1'].seeds)} " + " ".join(f"{k}={met['primary_person'][k]['AP']:.3f}" for k in scores))
        out[str(f)] = {"runs": per, "summary": aggregate_metrics([p["metrics"] for p in per])}
    payload = base_payload(ctx, "E2")
    payload["draws"] = list(draws)
    payload["by_fraction"] = out
    write("E2", payload)
    fig_E2(payload)


# ---------------------------------------------------------------------------
# E3
# ---------------------------------------------------------------------------

def E3(ctx: Context, draws):
    cfg = ctx.cfg
    draws = cfg["E3"].get("draws", draws)
    cells = []
    for h in cfg["E3"]["h_max"]:
        for p in cfg["E3"]["prior"]:
            per = []
            for d in draws:
                wg = working_graph(ctx, d, cfg["seed_fraction"])
                p1, info, _ = run_lbp_on(ctx, wg, cfg["E3"].get("scheme", "channel_multi"), prior=p, h_max=h)
                met = evaluate(ctx, wg, {"lbp": p1}, tie_seed=d)["primary_person"]["lbp"]
                not_seed = np.ones(wg.n, bool); not_seed[wg.seeds_local] = False
                unl = not_seed & wg.is_person()
                unl[wg.local(np.intersect1d(wg.heldout_all, wg.nodes))] = False
                per.append({"draw": d, "AP": met["AP"], "P@50": met["P@50"], "converged": info["converged"], "iterations": info["iterations"],
                            "median_belief_unlabelled": float(np.median(p1[unl])), "q90_belief_unlabelled": float(np.percentile(p1[unl], 90)),
                            "frac_unlabelled_above_0.99": float(np.mean(p1[unl] > 0.99))})
            cell = {"h_max": h, "prior": p, "AP_mean": float(np.mean([x["AP"] for x in per])), "AP_std": float(np.std([x["AP"] for x in per])),
                    "frac_converged": float(np.mean([x["converged"] for x in per])), "iterations_mean": float(np.mean([x["iterations"] for x in per])),
                    "median_belief_unlabelled_mean": float(np.mean([x["median_belief_unlabelled"] for x in per])),
                    "frac_unlabelled_above_0.99_mean": float(np.mean([x["frac_unlabelled_above_0.99"] for x in per])), "runs": per}
            cells.append(cell)
            log(f"E3 h={h} prior={p}: AP {cell['AP_mean']:.3f}±{cell['AP_std']:.3f} conv {cell['frac_converged']:.1f} it {cell['iterations_mean']:.0f} median unl {cell['median_belief_unlabelled_mean']:.3f}")
    payload = base_payload(ctx, "E3")
    payload["draws"] = list(draws)
    payload["scheme"] = cfg["E3"].get("scheme", "channel_multi")
    payload["cells"] = cells
    write("E3", payload)
    fig_E3(payload)


# ---------------------------------------------------------------------------
# E4
# ---------------------------------------------------------------------------

def E4(ctx: Context, draws):
    cfg = ctx.cfg
    e = cfg["E4"]
    wg = working_graph(ctx, e["draw"], cfg["seed_fraction"])
    curves = {}
    for dmp in e["damping"]:
        p1, info, _ = run_lbp_on(ctx, wg, e.get("scheme", "channel_multi"), h_max=e.get("h_max", cfg["h_max"]), damping=dmp, max_iter=e["max_iter"], tol=e["tol"])
        r = np.array(info["residuals"])
        osc = int(np.sum(np.diff(r) > 0))
        curves[str(dmp)] = {"residuals": info["residuals"], "converged": info["converged"], "iterations": info["iterations"],
                            "final_residual": float(r[-1]), "n_increases": osc, "seconds": info["seconds"]}
        log(f"E4 damping {dmp}: iters {info['iterations']} final resid {r[-1]:.2e} increases {osc}")
    payload = base_payload(ctx, "E4")
    payload["graph"] = graph_summary(wg)
    payload["curves"] = curves
    write("E4", payload)
    fig_E4(payload)


# ---------------------------------------------------------------------------
# E5
# ---------------------------------------------------------------------------

def sample_walk_subgraphs(wg: WorkingGraph, e: dict, rng: np.random.Generator):
    """Connected subgraphs of e['size_min']..e['size_max'] nodes by random walk from a seed.
    Returns (list of (n, sub_edges, edge_index_into_wg, seeds_sub, width), refused, attempts)."""
    adj = [[] for _ in range(wg.n)]
    for k, (a, b) in enumerate(wg.local_edges):
        adj[a].append((b, k)); adj[b].append((a, k))
    subgraphs, refused, attempts = [], 0, 0
    while len(subgraphs) < e["n_subgraphs"] and attempts < 20 * e["n_subgraphs"]:
        attempts += 1
        size = int(rng.integers(e["size_min"], e["size_max"] + 1))
        start = int(rng.choice(wg.seeds_local))
        nodes = [start]; seen = {start}; cur = start; steps = 0
        while len(nodes) < size and steps < 50 * size:
            steps += 1
            cur, _ = adj[cur][rng.integers(len(adj[cur]))]
            if cur not in seen:
                seen.add(cur); nodes.append(cur)
        if len(nodes) < size:
            continue
        nodes = np.array(sorted(nodes)); pos = {int(v): i for i, v in enumerate(nodes)}
        sel = np.array(sorted({k for v in nodes for (u, k) in adj[v] if u in pos and v < u}))
        sub_edges = np.array([[pos[int(wg.local_edges[k, 0])], pos[int(wg.local_edges[k, 1])]] for k in sel])
        n = len(nodes)
        _, width = min_degree_order(n, sub_edges)
        if width > e["max_width"]:
            refused += 1
            continue
        seeds_sub = [pos[int(s)] for s in wg.seeds_local if int(s) in pos]
        subgraphs.append((n, sub_edges, sel, seeds_sub, width))
    return subgraphs, refused, attempts


def E5(ctx: Context, draws):
    """Approximation error on small subgraphs. Subgraphs are sampled once by
    random walk from a seed (so each contains at least one clamped node) and
    evaluated under two couplings: the fixed E1 h_max and 0.3 (the toy value),
    the second clearly labelled as not the E1 config."""
    cfg = ctx.cfg
    e = cfg["E5"]
    wg = working_graph(ctx, e["draw"], cfg["seed_fraction"])
    rng = np.random.default_rng(e["rng_seed"])
    w_main, _ = WEIGHT_SCHEMES[e.get("scheme", "channel_multi")](wg.ce)
    subgraphs, refused, attempts = sample_walk_subgraphs(wg, e, rng)
    h_values = {"E1": e.get("h_max", cfg["h_max"]), "toy_scale": 0.3}
    results = {}
    for label, h in h_values.items():
        rows = []
        for n, sub_edges, sel, seeds_sub, width in subgraphs:
            mrf = build_mrf(n, sub_edges, w_main[sel], cfg["prior"], seeds_pos=seeds_sub, h_max=h)
            res = run_lbp(mrf, damping=cfg["damping"], max_iter=cfg["max_iter"], tol=1e-8)
            t = time.time(); bf = brute_force_marginals(mrf); t_bf = time.time() - t
            t = time.time(); ve, w2 = variable_elimination_marginals(mrf); t_ve = time.time() - t
            err = np.abs(res.beliefs - bf)
            rows.append({"n": n, "edges": int(len(sub_edges)), "cycles": int(len(sub_edges) - n + 1), "induced_width": int(w2),
                         "n_seeds": len(seeds_sub), "lbp_converged": res.converged, "lbp_iterations": res.iterations,
                         "max_err": float(err.max()), "mean_err": float(err.mean()), "ve_bf_max_diff": float(np.abs(ve - bf).max()),
                         "t_bf": round(t_bf, 4), "t_ve": round(t_ve, 4)})
        me = [r["max_err"] for r in rows]
        results[label] = {"h_max": h, "subgraphs": rows, "summary": {
            "max_err_mean": float(np.mean(me)), "max_err_max": float(np.max(me)), "mean_err_mean": float(np.mean([r["mean_err"] for r in rows])),
            "corr_max_err_cycles": float(np.corrcoef(me, [r["cycles"] for r in rows])[0, 1]) if np.std(me) > 0 else None,
            "corr_max_err_width": float(np.corrcoef(me, [r["induced_width"] for r in rows])[0, 1]) if np.std(me) > 0 else None,
            "frac_converged": float(np.mean([r["lbp_converged"] for r in rows]))}}
        log(f"E5 h_max={h} ({label}): max_err mean {np.mean(me):.4g} max {np.max(me):.4g}; converged {results[label]['summary']['frac_converged']:.2f}")
    payload = base_payload(ctx, "E5")
    payload["graph"] = graph_summary(wg)
    payload["refused_width_over_max"] = refused
    payload["attempts"] = attempts
    payload["by_h_max"] = results
    write("E5", payload)
    fig_E5(payload)


# ---------------------------------------------------------------------------
# E6
# ---------------------------------------------------------------------------

def add_noise(wg: WorkingGraph, level: float, rng: np.random.Generator) -> tuple[CollapsedEdges, np.ndarray, dict]:
    """Add level * E random person-person edges with one record on a channel sampled
    from the working graph's empirical record distribution over channels."""
    ce = wg.ce
    m = int(round(level * len(ce)))
    if m == 0:
        return ce, wg.local_edges, {"added": 0}
    persons = np.flatnonzero(wg.is_person())
    chan_p = ce.count_by_etype.sum(axis=0).astype(np.float64); chan_p /= chan_p.sum()
    a = rng.choice(persons, size=m); b = rng.choice(persons, size=m)
    keep = a != b
    a, b = a[keep], b[keep]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo.astype(np.int64) * wg.n + hi
    existing = wg.local_edges[:, 0].astype(np.int64) * wg.n + wg.local_edges[:, 1]
    key, idx = np.unique(key, return_index=True)
    novel = ~np.isin(key, existing)
    lo, hi = lo[idx][novel], hi[idx][novel]
    k = len(lo)
    chan = rng.choice(7, size=k, p=chan_p)
    cbe = np.zeros((k, 7), dtype=np.int64); cbe[np.arange(k), chan] = 1
    new = CollapsedEdges(
        pairs=np.concatenate([ce.pairs, wg.nodes[np.stack([lo, hi], axis=1)]]),
        count=np.concatenate([ce.count, np.ones(k, dtype=np.int64)]),
        count_by_etype=np.concatenate([ce.count_by_etype, cbe]),
        n_channels=np.concatenate([ce.n_channels, np.ones(k, dtype=np.int64)]),
        t_min=np.concatenate([ce.t_min, np.zeros(k, dtype=np.int64)]), t_max=np.concatenate([ce.t_max, np.zeros(k, dtype=np.int64)]),
        weight_sum=np.concatenate([ce.weight_sum, np.ones(k)]), self_loops_dropped=ce.self_loops_dropped)
    local_edges = np.concatenate([wg.local_edges, np.stack([lo, hi], axis=1)])
    return new, local_edges, {"added": int(k), "requested": m, "channel_distribution": {ETYPE_NAMES[c]: float(chan_p[c]) for c in range(7)}}


E6_RUNS = OUT / "E6_runs"


def E6(ctx: Context, draws):
    """One checkpoint file per (level, draw) under results/vast2020/E6_runs/; draws
    are the outer loop so a draw completes across all levels before the next
    starts. E6_assemble builds results.json from whatever checkpoints exist."""
    cfg = ctx.cfg
    names = cfg["E6"].get("methods")
    E6_RUNS.mkdir(parents=True, exist_ok=True)
    for d in draws:
        for level in cfg["E6"]["noise_levels"]:
            f = E6_RUNS / f"level_{level}_draw_{d}.json"
            if f.exists():
                continue
            graphs = graphs_for(ctx, d, cfg["seed_fraction"], names)
            scores, info, data = score_methods(ctx, graphs, noise=(level, 1000 + d), method_names=names)
            met = evaluate_all(ctx, graphs, scores, tie_seed=d)
            rec = {"level": level, "draw": d, "noise": {m: data[m][2] for m in data}, "n_edges": {m: int(len(data[m][0])) for m in data}, "metrics": met,
                   "lbp": {k: {kk: vv for kk, vv in v.items() if kk != "residuals"} for k, v in info.items()}}
            f.write_text(json.dumps(rec))
            log(f"E6 level={level} draw {d}: " + " ".join(f"{k}={met['primary_person'][k]['AP']:.3f}" for k in scores))
    E6_assemble(ctx)


def E6_assemble(ctx: Context):
    """results.json from the checkpoints: per level, the draws completed at every level."""
    cfg = ctx.cfg
    recs = [json.loads(f.read_text()) for f in sorted(E6_RUNS.glob("level_*_draw_*.json"))]
    levels = cfg["E6"]["noise_levels"]
    by = {}
    for r in recs:
        by.setdefault(str(r["level"]), {})[r["draw"]] = r
    complete = sorted(set.intersection(*[set(v) for v in by.values()])) if len(by) == len(levels) else []
    out = {}
    for level in levels:
        per = [by.get(str(level), {})[d] for d in complete if d in by.get(str(level), {})]
        if per:
            out[str(level)] = {"runs": per, "draws": [p["draw"] for p in per], "summary": aggregate_metrics([p["metrics"] for p in per])}
    payload = base_payload(ctx, "E6")
    payload["draws_complete_at_all_levels"] = complete
    payload["checkpoints"] = {k: sorted(v) for k, v in by.items()}
    payload["by_level"] = out
    write("E6", payload)
    if out and len(out) == len(levels):
        fig_E6(payload)
    log(f"E6 assembled: draws complete at all levels {complete}; checkpoints {payload['checkpoints']}")


# ---------------------------------------------------------------------------
# E7 and viewer export
# ---------------------------------------------------------------------------

def best_test_run(ctx: Context) -> tuple[str, int]:
    """Best LBP method by mean test-draw AP (primary), then its best test draw. Read from E1 results."""
    e1 = json.loads((OUT / "E1" / "results.json").read_text())
    lbp_names = [m["name"] for m in ctx.cfg["methods"] if m["kind"] == "lbp"]
    summ = e1.get("summary_test") or e1["summary_dev"]
    best = max(lbp_names, key=lambda k: summ["primary_person"][k]["AP"]["mean"])
    runs = [r for r in e1["runs"] if r["split"] == ("test" if "summary_test" in e1 else "dev")]
    draw = max(runs, key=lambda r: r["metrics"]["primary_person"][best]["AP"])["draw"]
    return best, draw


def E7(ctx: Context, draws):
    cfg = ctx.cfg
    e = cfg["E7"]
    name, draw = (e["method"], e["draw"]) if e.get("draw") is not None else best_test_run(ctx)
    m = next(x for x in cfg["methods"] if x["name"] == name)
    mode = m.get("graph", "hop1")
    graphs = graphs_for(ctx, draw, cfg["seed_fraction"])
    wg = graphs[mode]
    scores, info, _ = score_methods(ctx, graphs)
    main = scores[name]
    kw = {"k_min": cfg.get("evidence_k_min", 3)} if m["scheme"].startswith("evidence") else {}
    w_main, _ = WEIGHT_SCHEMES[m["scheme"]](wg.ce, **kw)
    not_seed = np.ones(wg.n, bool); not_seed[wg.seeds_local] = False
    cand = np.flatnonzero(not_seed & wg.is_person())
    top = cand[rank_order(main[cand], draw)[: e["top_k"]]]
    # multi-source UCS: virtual node wg.n linked to every seed with w = 1 (cost 0).
    # Category and country nodes get belief 0 here, i.e. infinite intermediate
    # cost, so a path never runs through a hub everyone touches (decision D2).
    v_edges = np.concatenate([wg.local_edges, np.stack([np.full(len(wg.seeds_local), wg.n), wg.seeds_local], axis=1)])
    v_w = np.concatenate([w_main, np.ones(len(wg.seeds_local))])
    path_b = main.copy()
    path_b[np.isin(wg.ntype_local, cfg["no_expand_types"])] = 0.0
    v_b = np.concatenate([path_b, [1.0]])
    heldout_local = set(wg.local(np.intersect1d(wg.heldout_all, wg.nodes)).tolist())
    edge_index = {(int(a), int(b)): k for k, (a, b) in enumerate(wg.local_edges)}
    paths = []
    for t in top:
        path, cost, expanded = evidence_path(wg.n + 1, v_edges, v_w, v_b, wg.n, int(t))
        path = path[1:]
        steps = []
        for a, b in zip(path, path[1:]):
            k = edge_index.get((min(a, b), max(a, b)))
            cbe = wg.ce.count_by_etype[k]
            steps.append({"from": int(wg.nodes[a]), "to": int(wg.nodes[b]), "weight": float(w_main[k]), "records": int(wg.ce.count[k]),
                          "channels": {ETYPE_NAMES[c]: int(cbe[c]) for c in range(7) if cbe[c]}})
        rec = {"target": int(wg.nodes[t]), "target_label": "held-out positive" if int(t) in heldout_local else "unlabelled",
               "belief": float(main[t]), "nearest_seed": int(wg.nodes[path[0]]) if path else None, "cost": cost, "nodes_expanded": expanded,
               "path": [int(wg.nodes[p]) for p in path], "path_beliefs": [float(main[p]) for p in path], "steps": steps}
        paths.append(rec)
        log(f"E7 target {rec['target']} ({rec['target_label']}, belief {rec['belief']:.4f}): " + " -> ".join(str(x) for x in rec["path"]) +
            f"  cost {cost:.2f}; " + "; ".join(f"{s['from']}-{s['to']} " + ",".join(f"{c}x{n}" for c, n in s['channels'].items()) + f" w={s['weight']:.3f}" for s in steps))
    payload = base_payload(ctx, "E7")
    payload["method"], payload["draw"], payload["graph_mode"] = name, draw, mode
    payload["graph"] = graph_summary(wg)
    payload["paths"] = paths
    write("E7", payload)
    fig_E7(payload)
    viewer_export(ctx, wg, scores, info, paths, w_main, name)


def viewer_export(ctx: Context, wg: WorkingGraph, scores: dict, info: dict, paths: list, w_main: np.ndarray, main_name: str):
    cfg = ctx.cfg
    main = scores[main_name]
    seeds = set(wg.seeds_local.tolist())
    heldout = set(wg.local(np.intersect1d(wg.heldout_all, wg.nodes)).tolist())
    order = rank_order(main, wg.draw)
    keep = list(order[:2000]) + [i for i in range(wg.n) if i in seeds or i in heldout]
    keep = list(dict.fromkeys(int(i) for i in keep))
    # True ranks (additive keys, docs/notes.md section 4b). Candidates are the non-seed
    # nodes of the whole working graph, not the exported rows: "person" is the paper's
    # primary scope (D1), "all" every node type. Each rank is the [lo, hi] range of the
    # node's tied block under that method; null where the node is not a candidate.
    not_seed = np.ones(wg.n, bool); not_seed[wg.seeds_local] = False
    scopes = {"person": not_seed & wg.is_person(), "all": not_seed}
    ranges = {m: {sc: tie_rank_ranges(s, mask) for sc, mask in scopes.items()} for m, s in scores.items()}
    def row_ranks(i):
        return {m: {sc: ([int(ranges[m][sc][0][i]), int(ranges[m][sc][1][i])] if scopes[sc][i] else None) for sc in scopes} for m in scores}
    # Direct links to seeds (additive key `seed_links`, docs/notes.md section 4b): for each
    # exported row, every working-graph edge that joins it to a seed. Supplied data: the
    # record counts per channel. Our choice: "strongest" is the link with the largest weight
    # under the file's method (ties broken by more records, then smaller seed id).
    is_seed = np.zeros(wg.n, bool); is_seed[wg.seeds_local] = True
    ea, eb = wg.local_edges[:, 0], wg.local_edges[:, 1]
    touch = [(int(a), int(b), int(k)) for a, b, k in zip(ea[is_seed[eb]], eb[is_seed[eb]], np.flatnonzero(is_seed[eb]))]
    touch += [(int(b), int(a), int(k)) for a, b, k in zip(ea[is_seed[ea]], eb[is_seed[ea]], np.flatnonzero(is_seed[ea]))]
    keepset = set(keep)
    by_node: dict = {}
    for nd, sd, k in touch:
        if nd in keepset:
            by_node.setdefault(nd, []).append((sd, k))
    def edge_channels(k):
        cbe = wg.ce.count_by_etype[k]
        return {ETYPE_NAMES[c]: int(cbe[c]) for c in range(7) if cbe[c]}
    def seed_links(i):
        links = by_node.get(i, [])
        channels: dict = {}
        for _, k in links:
            for name, cnt in edge_channels(k).items():
                channels[name] = channels.get(name, 0) + cnt
        strongest = None
        if links:
            sd, k = max(links, key=lambda t: (float(w_main[t[1]]), int(wg.ce.count[t[1]]), -int(wg.nodes[t[0]])))
            strongest = {"seed": int(wg.nodes[sd]), "records": int(wg.ce.count[k]), "weight": float(w_main[k]), "channels": edge_channels(k)}
        return {"n_seeds_direct": len({sd for sd, _ in links}), "records": int(sum(int(wg.ce.count[k]) for _, k in links)),
                "channels": channels, "strongest": strongest,
                "n_seeds_two_hop": int(scores["two_hop_count"][i]) if "two_hop_count" in scores else None}
    # Every direct link of a row to a seed (additive row key `direct_links`, docs/notes.md
    # section 4b), strongest first by records, then smaller seed id. Supplied data only:
    # the seed id and the record counts per channel. No weight, so the story and the
    # Analyst view can draw all of a row's links without a modelling choice in them.
    def direct_links(i):
        out = [{"seed": int(wg.nodes[sd]), "records": int(wg.ce.count[k]), "channels": edge_channels(k)} for sd, k in by_node.get(i, [])]
        return sorted(out, key=lambda d: (-d["records"], d["seed"]))
    rows = []
    for rank, i in enumerate(keep):
        rows.append({"rank": rank + 1, "node": int(wg.nodes[i]), "type": NODE_TYPE_NAMES.get(int(wg.ntype_local[i]), "unknown"),
                     "status": "seed" if i in seeds else ("held-out positive" if i in heldout else "unlabelled"),
                     "scores": {m: float(s[i]) for m, s in scores.items()}, "ranks": row_ranks(i), "seed_links": seed_links(i), "direct_links": direct_links(i)})
    path_nodes = sorted({n for p in paths for n in p["path"]})
    loc = wg.local(np.array(path_nodes))
    pn = set(path_nodes)
    sub_edges = []
    for k, (a, b) in enumerate(wg.local_edges):
        ga, gb = int(wg.nodes[a]), int(wg.nodes[b])
        if ga in pn and gb in pn:
            cbe = wg.ce.count_by_etype[k]
            sub_edges.append({"source": ga, "target": gb, "weight": float(w_main[k]), "records": int(wg.ce.count[k]),
                              "channels": {ETYPE_NAMES[c]: int(cbe[c]) for c in range(7) if cbe[c]}})
    # Story subgraph (additive top-level key `story_subgraph`, docs/notes.md section 4b):
    # the seeds and the first 25 picks under the file's method, with every working-graph
    # edge among them. "First 25 picks" are the first 25 candidate persons in the paper's
    # rank order (D1: persons are the primary scope), the same order P@25 is computed on.
    person_cand = scopes["person"]
    picks = [int(i) for i in order if person_cand[i]][:25]
    story_local = sorted(seeds) + picks
    story_set = set(story_local)
    def node_status(i):
        return "seed" if i in seeds else ("held-out positive" if i in heldout else "unlabelled")
    story_edges = []
    for k, (a, b) in enumerate(wg.local_edges):
        if int(a) in story_set and int(b) in story_set:
            story_edges.append({"source": int(wg.nodes[a]), "target": int(wg.nodes[b]), "weight": float(w_main[k]),
                                "records": int(wg.ce.count[k]), "channels": edge_channels(k)})
    story = {"scope": "person", "picks": [int(wg.nodes[i]) for i in picks],
             "nodes": [{"node": int(wg.nodes[i]), "type": NODE_TYPE_NAMES.get(int(wg.ntype_local[i]), "unknown"), "status": node_status(i)} for i in story_local],
             "edges": story_edges}
    viewer = {
        "testbed": "vast2020", "draw": wg.draw, "method": main_name, "config": cfg, "graph": graph_summary(wg),
        "ranked": rows,
        "path_subgraph": {"nodes": [{"node": n, "belief": float(main[l]), "type": NODE_TYPE_NAMES.get(int(wg.ntype_local[l]), "unknown"),
                                     "status": "seed" if int(l) in seeds else ("held-out positive" if int(l) in heldout else "unlabelled")}
                                    for n, l in zip(path_nodes, loc)],
                          "edges": sub_edges, "paths": paths},
        "residuals": {k: v["residuals"] for k, v in info.items()},
        "n_candidates": {sc: int(mask.sum()) for sc, mask in scopes.items()},
        "story_subgraph": story,
    }
    p = OUT / "E1" / "viewer.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(viewer))
    log(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

LABELS = {"lbp_channel_multi": "LBP raw channel_multi", "lbp_uniform": "LBP uniform", "lbp_norm": "LBP norm (B1)",
          "lbp_evidence_k": "LBP evidence_k (B2)", "lbp_evidence_norm": "LBP evidence_norm (B2+B1)", "lbp_evidence_expand": "LBP evidence, expanded graph (B2)",
          "lbp_pseudoneg_channel_multi": "LBP raw + pseudo-neg (B3)", "lbp_pseudoneg_norm": "LBP norm + pseudo-neg (B3)",
          "shortest_path": "shortest path", "max_direct_edge": "max direct edge", "sum_direct_edges": "sum direct edges",
          "two_hop_count": "2-hop count", "degree": "degree"}


def label(m):
    return LABELS.get(m, m)


COLORS = {"lbp_channel_multi": "#1f77b4", "lbp_uniform": "#aec7e8", "lbp_norm": "#2ca02c", "lbp_evidence_k": "#98df8a",
          "lbp_evidence_norm": "#9467bd", "lbp_evidence_expand": "#c5b0d5", "lbp_pseudoneg_channel_multi": "#ff9896",
          "lbp_pseudoneg_norm": "#7f7f7f", "shortest_path": "#bcbd22", "max_direct_edge": "#17becf", "sum_direct_edges": "#e377c2",
          "two_hop_count": "#ff7f0e", "degree": "#d62728"}


def color(m):
    return COLORS.get(m, None)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    return plt


def fig_E1(p):
    plt = _plt()
    split = "test" if "pr_mean_test" in p else "dev"
    n = sum(1 for r in p["runs"] if r["split"] == split)
    fig, ax = plt.subplots(figsize=(7, 5))
    for m, pr in p[f"pr_mean_{split}"].items():
        ax.plot(p["pr_grid"], pr, marker="o", ms=3, label=label(m), ls="--" if not m.startswith("lbp") else "-", color=color(m))
    ax.set_xlabel("recall (held-out person positives retained in graph)"); ax.set_ylabel("precision (interpolated)")
    ax.set_title(f"E1: precision-recall, mean over {n} {split} draws"); ax.set_ylim(0, 1); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "E1_pr.png", dpi=150); plt.close(fig)


def fig_E2(p):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    fr = sorted(p["by_fraction"], key=float)
    methods = [m for m in p["by_fraction"][fr[0]]["summary"]["primary_person"] if isinstance(p["by_fraction"][fr[0]]["summary"]["primary_person"][m], dict) and "AP" in p["by_fraction"][fr[0]]["summary"]["primary_person"][m]]
    for m in methods:
        ys = [p["by_fraction"][f]["summary"]["primary_person"][m]["AP"]["mean"] for f in fr]
        es = [p["by_fraction"][f]["summary"]["primary_person"][m]["AP"]["std"] for f in fr]
        ax.errorbar([float(f) for f in fr], ys, yerr=es, marker="o", capsize=2, label=label(m), ls="--" if not m.startswith("lbp") else "-", color=color(m))
    ax.set_xlabel("seed fraction of person positives"); ax.set_ylabel("AP (person positives)"); ax.set_title("E2: seed budget")
    ax.legend(fontsize=6); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(FIG / "E2_seed_budget.png", dpi=150); plt.close(fig)


def fig_E3(p):
    plt = _plt()
    hs = sorted({c["h_max"] for c in p["cells"]}); ps = sorted({c["prior"] for c in p["cells"]})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for key, ax, title in (("AP_mean", axes[0], "AP (person positives)"), ("median_belief_unlabelled_mean", axes[1], "median belief, unlabelled persons")):
        M = np.array([[next(c[key] for c in p["cells"] if c["h_max"] == h and c["prior"] == pr) for h in hs] for pr in ps])
        im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(hs))); ax.set_xticklabels(hs); ax.set_yticks(range(len(ps))); ax.set_yticklabels(ps)
        ax.set_xlabel("h_max"); ax.set_ylabel("prior"); ax.set_title(title)
        for i in range(len(ps)):
            for j in range(len(hs)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="w" if M[i, j] < 0.6 else "k", fontsize=8)
        fig.colorbar(im, ax=ax)
    fig.suptitle("E3: coupling and prior sweep (sensitivity, not tuning)"); fig.tight_layout(); fig.savefig(FIG / "E3_sweep.png", dpi=150); plt.close(fig)


def fig_E4(p):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 4))
    for d, c in p["curves"].items():
        ax.semilogy(range(1, len(c["residuals"]) + 1), c["residuals"], label=f"damping {d}")
    ax.set_xlabel("sweep"); ax.set_ylabel("max message change"); ax.set_title("E4: convergence on one E1 graph"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "E4_convergence.png", dpi=150); plt.close(fig)


def fig_E5(p):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for (label, cond), mk in zip(p["by_h_max"].items(), ("o", "^")):
        s = cond["subgraphs"]
        sc = axes[0].scatter([r["cycles"] for r in s], [r["max_err"] for r in s], c=[r["induced_width"] for r in s], cmap="viridis",
                             marker=mk, label=f"h_max={cond['h_max']} ({label})", vmin=2, vmax=8)
    axes[0].set_xlabel("cycles (edges - nodes + 1)"); axes[0].set_ylabel("max |LBP - exact|"); axes[0].set_yscale("symlog", linthresh=1e-6)
    axes[0].set_title("E5: LBP error vs cycles"); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    fig.colorbar(sc, ax=axes[0], label="VE induced width")
    s = p["by_h_max"]["E1"]["subgraphs"]
    axes[1].scatter([r["n"] for r in s], [r["t_ve"] for r in s], label="variable elimination")
    axes[1].scatter([r["n"] for r in s], [r["t_bf"] for r in s], label="brute force", marker="x")
    axes[1].set_xlabel("nodes"); axes[1].set_ylabel("seconds"); axes[1].set_yscale("log"); axes[1].set_title("exact inference runtime"); axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "E5_approximation.png", dpi=150); plt.close(fig)


def fig_E6(p):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    lv = sorted(p["by_level"], key=float)
    methods = [m for m in p["by_level"][lv[0]]["summary"]["primary_person"] if isinstance(p["by_level"][lv[0]]["summary"]["primary_person"][m], dict) and "AP" in p["by_level"][lv[0]]["summary"]["primary_person"][m]]
    for m in methods:
        ys = [p["by_level"][l]["summary"]["primary_person"][m]["AP"]["mean"] for l in lv]
        es = [p["by_level"][l]["summary"]["primary_person"][m]["AP"]["std"] for l in lv]
        ax.errorbar([float(l) for l in lv], ys, yerr=es, marker="o", capsize=2, label=label(m), ls="--" if not m.startswith("lbp") else "-", color=color(m))
    nd = len(p.get("draws_complete_at_all_levels", []))
    ax.set_xlabel("random edges added, fraction of working-graph edges"); ax.set_ylabel("AP (person positives)")
    ax.set_title(f"E6: noise injection, mean over {nd} draws {p.get('draws_complete_at_all_levels', [])}", fontsize=9)
    ax.legend(fontsize=6); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(FIG / "E6_noise.png", dpi=150); plt.close(fig)


def fig_E7(p):
    plt = _plt()
    import networkx as nx
    path = p["paths"][0]
    G = nx.Graph()
    for s in path["steps"]:
        G.add_edge(s["from"], s["to"], label=", ".join(f"{c}x{n}" for c, n in s["channels"].items()) + f"\nw={s['weight']:.2f}")
    pos = {n: (i, 0) for i, n in enumerate(path["path"])}
    fig, ax = plt.subplots(figsize=(1.8 * len(path["path"]) + 1, 2.8))
    colors = ["#2a9d8f"] + ["#8ecae6"] * (len(path["path"]) - 2) + ["#e76f51"]
    nx.draw_networkx_nodes(G, pos, nodelist=path["path"], node_color=colors, node_size=900, ax=ax)
    nx.draw_networkx_labels(G, pos, {n: f"{n}\nb={b:.2f}" for n, b in zip(path["path"], path["path_beliefs"])}, font_size=7, ax=ax)
    nx.draw_networkx_edges(G, pos, ax=ax)
    nx.draw_networkx_edge_labels(G, pos, nx.get_edge_attributes(G, "label"), font_size=7, ax=ax)
    ax.set_title(f"E7 ({p['method']}, draw {p['draw']}): seed {path['nearest_seed']} -> {path['target']} ({path['target_label']}), cost {path['cost']:.2f}", fontsize=9)
    ax.axis("off"); fig.tight_layout(); fig.savefig(FIG / "E7_path.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------------------

def merge(name: str):
    """Combine partial runs (results/vast2020/<name>_part*/results.json) into one."""
    import glob
    parts = sorted(glob.glob(str(OUT / f"{name}_part*" / "results.json")))
    if not parts:
        raise SystemExit(f"no partial results for {name}")
    payloads = [json.loads(pathlib.Path(p).read_text()) for p in parts]
    out = dict(payloads[0])
    out["config"] = json.loads(pathlib.Path(ROOT / "experiments" / "configs" / "vast2020.json").read_text())
    out["merged_from"] = parts
    if name == "E1":
        runs = sorted([r for p in payloads for r in p["runs"]], key=lambda r: r["draw"])
        seen = {}
        for r in runs:
            seen[r["draw"]] = r
        finalize_E1(out, list(seen.values()), payloads[0]["pr_grid"])
    elif name == "E2":
        out["by_fraction"] = {k: v for p in payloads for k, v in p["by_fraction"].items()}
    elif name == "E6":
        out["by_level"] = {k: v for p in payloads for k, v in p["by_level"].items()}
    elif name == "E3":
        out["cells"] = [c for p in payloads for c in p["cells"]]
    else:
        raise SystemExit(f"merge not defined for {name}")
    global SUFFIX
    SUFFIX = ""
    write(name, out)
    {"E1": fig_E1, "E2": fig_E2, "E3": fig_E3, "E6": fig_E6}[name](out)


EXPERIMENTS = {"E1": E1, "E2": E2, "E3": E3, "E4": E4, "E5": E5, "E6": E6, "E7": E7}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments", nargs="+", choices=list(EXPERIMENTS))
    ap.add_argument("--config", default=str(ROOT / "experiments" / "configs" / "vast2020.json"))
    ap.add_argument("--draws", type=int, default=None, help="use only the first N draws (smoke test)")
    ap.add_argument("--suffix", default="", help="results dir suffix, for partial runs merged later with 'merge'")
    ap.add_argument("--override", action="append", default=[], help="KEY=JSON, e.g. E3.prior=[0.5]")
    ap.add_argument("--merge", action="store_true", help="merge results/vast2020/<E>_part*/ into <E>/ and redraw the figure")
    args = ap.parse_args()
    cfg = json.loads(pathlib.Path(args.config).read_text())
    for ov in args.override:
        k, v = ov.split("=", 1)
        d = cfg
        parts = k.split(".")
        for part in parts[:-1]:
            d = d[part]
        d[parts[-1]] = json.loads(v)
    SUFFIX = args.suffix
    if args.merge:
        for name in args.experiments:
            if name == "E6":
                E6_assemble(load_context(cfg))
            else:
                merge(name)
        sys.exit(0)
    draws = cfg["draws"] if args.draws is None else cfg["draws"][: args.draws]
    ctx = load_context(cfg)
    log(f"context loaded: {ctx.n_ids} ids, {len(ctx.lab.positives)} positives")
    for name in args.experiments:
        log(f"=== {name} ===")
        EXPERIMENTS[name](ctx, draws)
    log("done")
