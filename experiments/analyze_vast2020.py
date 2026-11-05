"""Failure analysis and variant design for testbed 1 (docs/notes.md section 4a).

Usage: python experiments/analyze_vast2020.py A1 A2 A3 A4 B0 B1

A1  phase diagram on the draw-0 working graph (label-free)
A2  linear regime: belief vs degree / direct seed exposure (draw 0, E1 config)
A3  exact marginals on 5 small subgraphs also track degree (model, not inference)
A4  toy to real transition: background edges added to the 12-node toy
B0  seed-to-seed vs seed-to-random pair evidence on development draws 0..2
B1  saturation check for the degree-normalised scheme on draw 0 (label-free)

Each writes results/vast2020/<name>/results.json and a figure in docs/figures/.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from scipy.stats import spearmanr

from corroborate.baselines import max_direct_edge, sum_direct_edges
from corroborate.exact import brute_force_marginals
from corroborate.lbp import run_lbp
from corroborate.model import build_mrf
from corroborate.testbeds.vast2020 import WEIGHT_SCHEMES, weight_channel_multi, weight_norm_channel_multi
from run_vast2020 import FIG, OUT, ROOT, load_context, log, sample_walk_subgraphs, working_graph

CFG = json.loads((ROOT / "experiments" / "configs" / "vast2020.json").read_text())


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    return plt


def write(name, payload):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    payload["config"] = CFG
    (d / "results.json").write_text(json.dumps(payload, indent=1))
    log("wrote", d / "results.json")


def local_deg(wg):
    return np.bincount(wg.local_edges.ravel(), minlength=wg.n)


def unlabelled_mask(wg):
    m = wg.is_person().copy()
    m[wg.seeds_local] = False
    return m


def belief_stats(p1, mask, deg):
    b = p1[mask]
    return {"median": float(np.median(b)), "q90": float(np.percentile(b, 90)), "max": float(b.max()), "min": float(b.min()),
            "frac_above_0.99": float(np.mean(b > 0.99)), "frac_below_0.01": float(np.mean(b < 0.01)),
            "spearman_degree": float(spearmanr(b, deg[mask]).correlation)}


# ---------------------------------------------------------------------------

def A1(ctx):
    wg = working_graph(ctx, 0, CFG["seed_fraction"])
    w, _ = weight_channel_multi(wg.ce)
    deg = local_deg(wg)
    wdeg = np.bincount(wg.local_edges.ravel(), weights=np.concatenate([w, w]), minlength=wg.n)
    unl = unlabelled_mask(wg)
    mean_wdeg = float(wdeg[wg.is_person()].mean())
    bound = 1.0 / (2.0 * mean_wdeg)
    rows = []
    for prior in (0.3, 0.5):
        for h in (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05):
            mrf = build_mrf(wg.n, wg.local_edges, w, prior, seeds_pos=wg.seeds_local, h_max=h)
            t = time.time()
            r = run_lbp(mrf, damping=CFG["damping"], max_iter=CFG["max_iter"], tol=CFG["tol"])
            st = belief_stats(r.p1, unl, deg)
            st.update(prior=prior, h_max=h, converged=r.converged, iterations=r.iterations, seconds=round(time.time() - t, 1),
                      bound_ratio=2 * h * mean_wdeg)
            rows.append(st)
            log(f"A1 prior={prior} h={h}: median {st['median']:.4f} >0.99 {st['frac_above_0.99']:.3f} <0.01 {st['frac_below_0.01']:.3f} rho(deg) {st['spearman_degree']:.2f} it {r.iterations}")
    payload = {"analysis": "A1 phase diagram", "draw": 0, "n_nodes": wg.n, "n_edges": int(len(wg.ce)),
               "mean_degree_persons": float(deg[wg.is_person()].mean()), "mean_weighted_degree_persons": mean_wdeg,
               "stability_bound_h": bound, "rows": rows}
    write("A1", payload)
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for prior, mk in ((0.3, "s"), (0.5, "o")):
        rr = [x for x in rows if x["prior"] == prior]
        hs = [x["h_max"] for x in rr]
        axes[0].plot(hs, [x["median"] for x in rr], marker=mk, label=f"prior {prior}")
        axes[1].plot(hs, [x["frac_above_0.99"] + x["frac_below_0.01"] for x in rr], marker=mk, label=f"prior {prior}")
    for ax, yl, ttl in ((axes[0], "median belief of unlabelled persons", "A1: median belief vs h_max"),
                        (axes[1], "fraction saturated (>0.99 or <0.01)", "A1: saturation vs h_max")):
        ax.set_xscale("log"); ax.set_xlabel("h_max"); ax.set_ylabel(yl); ax.set_title(ttl); ax.grid(alpha=0.3)
        ax.axvline(bound, color="k", ls="--", lw=1, label=f"2 h <w-deg> = 1 at h={bound:.4f}")
        ax.axvline(CFG["h_max"], color="r", ls=":", lw=1, label=f"E1 h_max={CFG['h_max']}")
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "A1_phase_diagram.png", dpi=150); plt.close(fig)


def A2(ctx):
    wg = working_graph(ctx, 0, CFG["seed_fraction"])
    w, _ = weight_channel_multi(wg.ce)
    mrf = build_mrf(wg.n, wg.local_edges, w, CFG["prior"], seeds_pos=wg.seeds_local, h_max=CFG["h_max"])
    r = run_lbp(mrf, damping=CFG["damping"], max_iter=CFG["max_iter"], tol=CFG["tol"])
    deg = local_deg(wg)
    sde = sum_direct_edges(wg.n, wg.local_edges, w, wg.seeds_local)
    mde = max_direct_edge(wg.n, wg.local_edges, w, wg.seeds_local)
    unl = unlabelled_mask(wg)
    b = r.p1[unl]
    out = {"analysis": "A2 linear regime", "draw": 0, "h_max": CFG["h_max"], "prior": CFG["prior"],
           "spearman_belief_degree": float(spearmanr(b, deg[unl]).correlation),
           "spearman_belief_sum_direct_seed_edges": float(spearmanr(b, sde[unl]).correlation),
           "spearman_belief_max_direct_seed_edge": float(spearmanr(b, mde[unl]).correlation),
           "spearman_sum_direct_degree": float(spearmanr(sde[unl], deg[unl]).correlation),
           "spearman_max_direct_degree": float(spearmanr(mde[unl], deg[unl]).correlation),
           "frac_unlabelled_with_direct_seed_edge": float(np.mean(sde[unl] > 0)),
           "mean_degree": float(deg[unl].mean()), "mean_w": float(w.mean()),
           "ratio_2h_mean_degree": float(2 * CFG["h_max"] * deg[unl].mean()),
           "ratio_2h_mean_weighted_degree": float(2 * CFG["h_max"] * np.bincount(wg.local_edges.ravel(), weights=np.concatenate([w, w]), minlength=wg.n)[unl].mean()),
           "lbp": {"converged": r.converged, "iterations": r.iterations}}
    log("A2", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items() if k != "config"})
    write("A2", out)


def A3(ctx):
    e = dict(CFG["E5"]); e["n_subgraphs"] = 5
    wg = working_graph(ctx, e["draw"], CFG["seed_fraction"])
    subs, _, _ = sample_walk_subgraphs(wg, e, np.random.default_rng(e["rng_seed"]))
    w_main, _ = weight_channel_multi(wg.ce)
    rows = []
    for n, sub_edges, sel, seeds_sub, width in subs:
        deg = np.bincount(sub_edges.ravel(), minlength=n)
        row = {"n": n, "edges": int(len(sub_edges)), "width": int(width), "n_seeds": len(seeds_sub)}
        for label, h in (("E1", CFG["h_max"]), ("toy_scale", 0.3)):
            mrf = build_mrf(n, sub_edges, w_main[sel], CFG["prior"], seeds_pos=seeds_sub, h_max=h)
            bf = brute_force_marginals(mrf)[:, 1]
            lb = run_lbp(mrf, damping=CFG["damping"], max_iter=500, tol=1e-10).p1
            m = np.ones(n, bool); m[seeds_sub] = False
            row[label] = {"h_max": h, "spearman_exact_degree": float(spearmanr(bf[m], deg[m]).correlation),
                          "spearman_lbp_degree": float(spearmanr(lb[m], deg[m]).correlation),
                          "max_abs_lbp_minus_exact": float(np.abs(lb - bf).max()),
                          "exact_range": [float(bf[m].min()), float(bf[m].max())]}
        rows.append(row)
        log(f"A3 n={n} E={len(sub_edges)}: E1 rho(exact,deg)={row['E1']['spearman_exact_degree']:.2f} rho(lbp,deg)={row['E1']['spearman_lbp_degree']:.2f}; h=0.3 rho(exact,deg)={row['toy_scale']['spearman_exact_degree']:.2f}")
    write("A3", {"analysis": "A3 exact marginals vs degree", "subgraphs": rows,
                 "mean_spearman_exact_degree_E1": float(np.mean([r["E1"]["spearman_exact_degree"] for r in rows])),
                 "mean_spearman_lbp_degree_E1": float(np.mean([r["E1"]["spearman_lbp_degree"] for r in rows]))})


def A4(ctx=None):
    from e0_toy import toy_graph
    names, edges, w, seed, truth = toy_graph()
    ix = {s: i for i, s in enumerate(names)}
    n0 = len(names)
    h_max, prior, w_bg = 0.3, 0.5, 0.3
    rows = []
    for m in (0, 2, 5, 10, 20, 50, 100):
        wins, sat, bounds, conv, unsat_wins, b_vals, c_vals = [], [], [], [], [], [], []
        for rep in range(20):
            rng = np.random.default_rng(100 * m + rep)
            n_bg = max(2 * m, 30)
            n = n0 + n_bg
            new = []
            for v in range(n0):
                for u in rng.choice(n_bg, size=min(m, n_bg), replace=False):
                    new.append((v, n0 + int(u)))
            # background-to-background: about m edges per background node
            k = n_bg * m // 2
            if k:
                a = rng.integers(n_bg, size=k); b = rng.integers(n_bg, size=k)
                keep = a != b
                new += [(n0 + int(min(x, y)), n0 + int(max(x, y))) for x, y in zip(a[keep], b[keep])]
            new = sorted(set(new))
            E = np.concatenate([edges, np.array(new).reshape(-1, 2)]) if new else edges
            W = np.concatenate([w, np.full(len(new), w_bg)])
            mrf = build_mrf(n, E, W, prior, seeds_pos=seed, h_max=h_max)
            r = run_lbp(mrf, damping=0.5, max_iter=500, tol=1e-8)
            wins.append(bool(r.p1[ix["b"]] > r.p1[ix["c"]]))
            unsat_wins.append(bool(r.p1[ix["b"]] > r.p1[ix["c"]] and r.p1[ix["b"]] < 0.99 and r.p1[ix["c"]] < 0.99))
            b_vals.append(float(r.p1[ix["b"]])); c_vals.append(float(r.p1[ix["c"]]))
            sat.append(float(np.mean(r.p1[n0:] > 0.99)) if n_bg else 0.0)
            wdeg = np.bincount(E.ravel(), weights=np.concatenate([W, W]), minlength=n)
            bounds.append(float(2 * h_max * wdeg.mean()))
            conv.append(r.converged)
        rows.append({"m": m, "frac_corroboration_wins": float(np.mean(wins)), "frac_corroboration_wins_unsaturated": float(np.mean(unsat_wins)),
                     "frac_background_saturated": float(np.mean(sat)), "mean_belief_b": float(np.mean(b_vals)), "mean_belief_c": float(np.mean(c_vals)),
                     "bound_ratio_2h_mean_wdeg": float(np.mean(bounds)), "frac_converged": float(np.mean(conv))})
        log(f"A4 m={m}: b>c in {np.mean(wins):.2f} of reps (unsaturated {np.mean(unsat_wins):.2f}); b={np.mean(b_vals):.3f} c={np.mean(c_vals):.3f}; background saturated {np.mean(sat):.2f}; 2h<wdeg>={np.mean(bounds):.2f}")
    write("A4", {"analysis": "A4 toy to real transition", "h_max": h_max, "prior": prior, "background_edge_weight": w_bg, "rows": rows})
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r["m"] for r in rows], [r["frac_corroboration_wins"] for r in rows], marker="o", label="b (2 x 0.5) outranks c (1 x 0.6)")
    ax.plot([r["m"] for r in rows], [r["frac_corroboration_wins_unsaturated"] for r in rows], marker="^", label="same, with both beliefs below 0.99")
    ax.plot([r["m"] for r in rows], [r["frac_background_saturated"] for r in rows], marker="s", label="fraction of background nodes saturated")
    ax2 = ax.twinx(); ax2.plot([r["m"] for r in rows], [r["bound_ratio_2h_mean_wdeg"] for r in rows], color="gray", ls="--", label="2 h <weighted degree>")
    ax2.axhline(1, color="gray", lw=0.8); ax2.set_ylabel("2 h <weighted degree> (stability ratio)")
    ax.set_xscale("symlog", linthresh=1); ax.set_xlabel("background edges per node (w = 0.3)"); ax.set_ylabel("fraction"); ax.set_ylim(-0.02, 1.02)
    ax.set_title("A4: toy at prior 0.5, h_max 0.3, with added background"); ax.grid(alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="center right")
    fig.tight_layout(); fig.savefig(FIG / "A4_toy_transition.png", dpi=150); plt.close(fig)


def B0(ctx):
    bins_count = [1, 2, 3, 4, 5, 6, 11, 21, 10**9]
    labels_count = ["1", "2", "3", "4", "5", "6-10", "11-20", "21+"]
    ss_c, sr_c, ss_ch, sr_ch, per_draw = [], [], [], [], []
    for d in (0, 1, 2):
        wg = working_graph(ctx, d, CFG["seed_fraction"])
        is_seed = np.zeros(wg.n, bool); is_seed[wg.seeds_local] = True
        a, b = wg.local_edges[:, 0], wg.local_edges[:, 1]
        both = is_seed[a] & is_seed[b]
        one = (is_seed[a] ^ is_seed[b]) & wg.is_person()[a] & wg.is_person()[b]
        ss_c.append(wg.ce.count[both]); sr_c.append(wg.ce.count[one])
        ss_ch.append(wg.ce.n_channels[both]); sr_ch.append(wg.ce.n_channels[one])
        per_draw.append({"draw": d, "n_seeds": int(len(wg.seeds)), "seed_seed_pairs": int(both.sum()),
                         "possible_seed_pairs": int(len(wg.seeds) * (len(wg.seeds) - 1) // 2), "seed_person_pairs": int(one.sum()),
                         "seed_seed_count_median": float(np.median(wg.ce.count[both])) if both.any() else None,
                         "seed_person_count_median": float(np.median(wg.ce.count[one]))})
        log("B0", per_draw[-1])
    ss_c, sr_c, ss_ch, sr_ch = map(np.concatenate, (ss_c, sr_c, ss_ch, sr_ch))
    hc_ss = np.histogram(ss_c, bins=bins_count)[0] / max(len(ss_c), 1)
    hc_sr = np.histogram(sr_c, bins=bins_count)[0] / max(len(sr_c), 1)
    hch_ss = np.array([np.mean(ss_ch == 1), np.mean(ss_ch == 2), np.mean(ss_ch >= 3)]) if len(ss_ch) else np.zeros(3)
    hch_sr = np.array([np.mean(sr_ch == 1), np.mean(sr_ch == 2), np.mean(sr_ch >= 3)])
    cum_enrich = {}
    for k in (1, 2, 3, 4, 5, 6, 11):
        p_ss, p_sr = float(np.mean(ss_c >= k)) if len(ss_c) else 0.0, float(np.mean(sr_c >= k))
        cum_enrich[str(k)] = {"frac_seed_seed_at_least_k": p_ss, "frac_seed_person_at_least_k": p_sr,
                              "enrichment": (p_ss / p_sr) if p_sr > 0 else None}
    multi = {"frac_seed_seed_multichannel": float(np.mean(ss_ch >= 2)) if len(ss_ch) else 0.0, "frac_seed_person_multichannel": float(np.mean(sr_ch >= 2))}
    payload = {"analysis": "B0 seed-pair evidence (development draws 0,1,2; training labels only)", "per_draw": per_draw,
               "n_seed_seed_pairs": int(len(ss_c)), "n_seed_person_pairs": int(len(sr_c)),
               "count_hist_labels": labels_count, "count_hist_seed_seed": hc_ss.tolist(), "count_hist_seed_person": hc_sr.tolist(),
               "channels_hist_labels": ["1", "2", "3+"], "channels_hist_seed_seed": hch_ss.tolist(), "channels_hist_seed_person": hch_sr.tolist(),
               "cumulative_enrichment_by_min_count": cum_enrich, "multichannel": multi,
               "mean_count_seed_seed": float(ss_c.mean()) if len(ss_c) else None, "mean_count_seed_person": float(sr_c.mean())}
    log("B0 enrichment", {k: round(v["enrichment"], 2) if v["enrichment"] else None for k, v in cum_enrich.items()}, multi)
    write("B0", payload)
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(labels_count))
    axes[0].bar(x - 0.2, hc_ss, 0.4, label=f"seed-to-seed (n={len(ss_c)})"); axes[0].bar(x + 0.2, hc_sr, 0.4, label=f"seed-to-other person (n={len(sr_c)})")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels_count); axes[0].set_xlabel("records per pair"); axes[0].set_ylabel("fraction of pairs"); axes[0].legend(fontsize=8); axes[0].set_title("B0: record count per pair")
    x2 = np.arange(3)
    axes[1].bar(x2 - 0.2, hch_ss, 0.4, label="seed-to-seed"); axes[1].bar(x2 + 0.2, hch_sr, 0.4, label="seed-to-other person")
    axes[1].set_xticks(x2); axes[1].set_xticklabels(["1", "2", "3+"]); axes[1].set_xlabel("distinct channels per pair"); axes[1].legend(fontsize=8); axes[1].set_title("B0: channels per pair")
    fig.tight_layout(); fig.savefig(FIG / "B0_seed_pair_evidence.png", dpi=150); plt.close(fig)


def B1(ctx):
    wg = working_graph(ctx, 0, CFG["seed_fraction"])
    w, c = weight_norm_channel_multi(wg.ce)
    deg = local_deg(wg)
    wdeg = np.bincount(wg.local_edges.ravel(), weights=np.concatenate([w, w]), minlength=wg.n)
    unl = unlabelled_mask(wg)
    rows = []
    for h in (0.1, 0.2, 0.3, 0.4, 0.45):
        mrf = build_mrf(wg.n, wg.local_edges, w, CFG["prior"], seeds_pos=wg.seeds_local, h_max=h)
        t = time.time()
        r = run_lbp(mrf, damping=CFG["damping"], max_iter=CFG["max_iter"], tol=CFG["tol"])
        st = belief_stats(r.p1, unl, deg)
        st.update(h_max=h, converged=r.converged, iterations=r.iterations, seconds=round(time.time() - t, 1), bound_ratio=float(2 * h * wdeg[unl].mean()),
                  distinct_values_6dp=int(len(np.unique(np.round(r.p1[unl], 6)))))
        rows.append(st)
        log(f"B1 h={h}: median {st['median']:.4f} max {st['max']:.4f} >0.99 {st['frac_above_0.99']:.3f} rho(deg) {st['spearman_degree']:.2f} it {r.iterations} conv {r.converged} 2h<wdeg>={st['bound_ratio']:.3f}")
    write("B1", {"analysis": "B1 saturation check, norm_channel_multi, draw 0, label-free", "weights": c,
                 "mean_normalised_weight": float(w.mean()), "max_normalised_weight": float(w.max()),
                 "mean_weighted_degree_persons": float(wdeg[wg.is_person()].mean()), "max_weighted_degree": float(wdeg.max()), "rows": rows})


def B2(ctx):
    """Label-free saturation check for evidence_k and evidence_norm on the draw-0 hop-1 graph."""
    from corroborate.testbeds.vast2020 import weight_evidence_k, weight_evidence_norm
    wg = working_graph(ctx, 0, CFG["seed_fraction"])
    k_min = CFG.get("evidence_k_min", 3)
    deg = local_deg(wg)
    unl = unlabelled_mask(wg)
    out = {"analysis": "B2 saturation check, evidence schemes on the hop-1 graph, draw 0, label-free", "k_min": k_min}
    for name, fn, hs in (("evidence_k", weight_evidence_k, (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3)),
                         ("evidence_norm", weight_evidence_norm, (0.1, 0.2, 0.3, 0.45))):
        w, c = fn(wg.ce, k_min=k_min)
        keep = w > 0
        deg_ev = np.bincount(wg.local_edges[keep].ravel(), minlength=wg.n)
        wdeg = np.bincount(wg.local_edges.ravel(), weights=np.concatenate([w, w]), minlength=wg.n)
        rows = []
        for h in hs:
            mrf = build_mrf(wg.n, wg.local_edges, w, CFG["prior"], seeds_pos=wg.seeds_local, h_max=h)
            r = run_lbp(mrf, damping=CFG["damping"], max_iter=CFG["max_iter"], tol=CFG["tol"])
            st = belief_stats(r.p1, unl, deg)
            st.update(h_max=h, converged=r.converged, iterations=r.iterations, bound_ratio=float(2 * h * wdeg[unl].mean()),
                      spearman_evidence_degree=float(spearmanr(r.p1[unl], deg_ev[unl]).correlation),
                      frac_unlabelled_moved=float(np.mean(np.abs(r.p1[unl] - CFG["prior"]) > 1e-6)))
            rows.append(st)
            log(f"B2 {name} h={h}: median {st['median']:.4f} max {st['max']:.4f} >0.99 {st['frac_above_0.99']:.3f} rho(deg) {st['spearman_degree']:.2f} rho(evdeg) {st['spearman_evidence_degree']:.2f} moved {st['frac_unlabelled_moved']:.3f} it {r.iterations} 2h<wdeg>={st['bound_ratio']:.3f}")
        out[name] = {"weights": c, "edges_kept_fraction": float(keep.mean()), "mean_evidence_degree_persons": float(deg_ev[wg.is_person()].mean()),
                     "median_evidence_degree_persons": float(np.median(deg_ev[wg.is_person()])),
                     "frac_persons_with_no_evidence_edge": float(np.mean(deg_ev[wg.is_person()] == 0)),
                     "mean_weighted_degree_persons": float(wdeg[wg.is_person()].mean()), "max_weighted_degree": float(wdeg.max()), "rows": rows}
        log(f"B2 {name}: kept {keep.mean():.4f} of edges; mean evidence degree {deg_ev[wg.is_person()].mean():.1f}; persons with none {np.mean(deg_ev[wg.is_person()]==0):.3f}")
    write("B2", out)


ANALYSES = {"A1": A1, "A2": A2, "A3": A3, "A4": A4, "B0": B0, "B1": B1, "B2": B2}

if __name__ == "__main__":
    names = sys.argv[1:]
    ctx = load_context(CFG) if any(n != "A4" for n in names) else None
    for n in names:
        log(f"=== {n} ===")
        ANALYSES[n](ctx)
    log("done")
