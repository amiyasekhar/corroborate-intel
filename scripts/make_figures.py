"""Regenerate every report figure from the results JSON.

Usage: python scripts/make_figures.py

Writes PDF-ready PNGs at 300 dpi into docs/report/figures/. One fixed colour and
marker per method across every figure (METHOD_STYLE). No titles inside images;
the LaTeX caption carries them. Testbed 1 (VAST 2020) and testbed 2 (ICIJ)
never share an axis or a file. Sample sd (ddof=1) for every error bar.
Privacy rule (CLAUDE.md): ICIJ nodes not on the sanctions list are drawn as
"<type> <id>", never by name.
"""

from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
V = ROOT / "results" / "vast2020"
I = ROOT / "results" / "icij"
OUT = ROOT / "docs" / "report" / "figures"
DPI = 300
COL = 3.3      # one AAAI column, inches
WIDE = 7.0     # two columns

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 4, "grid.linewidth": 0.4, "grid.alpha": 0.3,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

# One style per method, shared by every figure. The raw LBP of each testbed
# (lbp_channel_multi on VAST, lbp_reltype on ICIJ) share the "raw LBP" style;
# they never appear on the same axes.
METHOD_STYLE = {
    "lbp_channel_multi":           dict(color="#1f77b4", marker="o", ls="-"),
    "lbp_reltype":                 dict(color="#1f77b4", marker="o", ls="-"),
    "lbp_uniform":                 dict(color="#9ecae1", marker="v", ls="-"),
    "lbp_norm":                    dict(color="#2ca02c", marker="s", ls="-"),
    "lbp_evidence_k":              dict(color="#98df8a", marker="^", ls="-"),
    "lbp_evidence_norm":           dict(color="#9467bd", marker="D", ls="-"),
    "lbp_evidence_expand":         dict(color="#c5b0d5", marker="<", ls="-"),
    "lbp_pseudoneg_channel_multi": dict(color="#ff9896", marker=">", ls="-"),
    "lbp_pseudoneg_norm":          dict(color="#7f7f7f", marker="P", ls="-"),
    "shortest_path":               dict(color="#bcbd22", marker="x", ls="--"),
    "max_direct_edge":             dict(color="#17becf", marker="*", ls="--"),
    "sum_direct_edges":            dict(color="#e377c2", marker="h", ls="--"),
    "two_hop_count":               dict(color="#ff7f0e", marker="d", ls="--"),
    "degree":                      dict(color="#d62728", marker="+", ls="--"),
}
SCHEME_STYLE = {"prior 0.3": dict(color="#8c564b", marker="s"), "prior 0.5": dict(color="#1f77b4", marker="o"),
                "reltype": METHOD_STYLE["lbp_reltype"], "norm_reltype": METHOD_STYLE["lbp_norm"],
                "E1 coupling": dict(color="#2ca02c", marker="o"), "toy-scale coupling": dict(color="#d62728", marker="^")}

written: list[str] = []


def load(path):
    return json.loads(path.read_text())


def style(m):
    s = METHOD_STYLE[m]
    return dict(color=s["color"], marker=s["marker"], linestyle=s["ls"])


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    written.append(str(p.relative_to(ROOT)))


def mean_sd(vals):
    v = np.asarray(vals, dtype=float)
    return float(np.nanmean(v)), (float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0)


# ---------------------------------------------------------------------------
# Testbed 1 (VAST 2020)
# ---------------------------------------------------------------------------

def vast_A1():
    r = load(V / "A1" / "results.json")
    bound, h_e1 = r["stability_bound_h"], r["config"]["h_max"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.4))
    for prior in (0.3, 0.5):
        rows = [x for x in r["rows"] if x["prior"] == prior]
        hs = [x["h_max"] for x in rows]
        st = SCHEME_STYLE[f"prior {prior}"]
        axes[0].plot(hs, [x["median"] for x in rows], label=f"prior {prior}", **st)
        axes[1].plot(hs, [x["frac_above_0.99"] + x["frac_below_0.01"] for x in rows], label=f"prior {prior}", **st)
    for ax, yl in ((axes[0], "median unlabelled belief"), (axes[1], "fraction saturated (>0.99 or <0.01)")):
        ax.set_xscale("log"); ax.set_xlabel("$h_{max}$"); ax.set_ylabel(yl); ax.grid(True)
        ax.axvline(bound, color="k", ls="--", lw=0.8, label=f"$2h\\langle w\\text{{-}}deg\\rangle=1$ ($h$={bound:.4f})")
        ax.axvline(h_e1, color="gray", ls=":", lw=0.8, label=f"E1 $h_{{max}}$={h_e1}")
        ax.legend(loc="best")
    save(fig, "vast_A1_phase_diagram.png")


def vast_A4():
    r = load(V / "A4" / "results.json")
    rows = r["rows"]; m = [x["m"] for x in rows]
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    ax.plot(m, [x["frac_corroboration_wins"] for x in rows], color="#2ca02c", marker="o", label="b ranks above c")
    ax.plot(m, [x["frac_corroboration_wins_unsaturated"] for x in rows], color="#2ca02c", marker="^", ls="--", label="b above c, both < 0.99")
    ax.plot(m, [x["frac_background_saturated"] for x in rows], color="#d62728", marker="s", label="background saturated")
    ax.set_xscale("symlog", linthresh=1); ax.set_xlabel("background edges per node"); ax.set_ylabel("fraction of repetitions / nodes"); ax.set_ylim(-0.03, 1.03); ax.grid(True)
    ax2 = ax.twinx(); ax2.plot(m, [x["bound_ratio_2h_mean_wdeg"] for x in rows], color="gray", ls=":", marker="x", label="$2h\\langle w\\text{-}deg\\rangle$")
    ax2.axhline(1, color="gray", lw=0.6); ax2.set_ylabel("$2h\\langle w\\text{-}deg\\rangle$")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right")
    save(fig, "vast_A4_toy_transition.png")


def vast_B0():
    r = load(V / "B0" / "results.json")
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.2))
    for ax, lab, a, b, xl in ((axes[0], r["count_hist_labels"], r["count_hist_seed_seed"], r["count_hist_seed_person"], "records per pair"),
                              (axes[1], r["channels_hist_labels"], r["channels_hist_seed_seed"], r["channels_hist_seed_person"], "distinct channels per pair")):
        x = np.arange(len(lab))
        ax.bar(x - 0.2, a, 0.4, color="#2ca02c", label=f"seed-seed (n={r['n_seed_seed_pairs']})")
        ax.bar(x + 0.2, b, 0.4, color="#7f7f7f", label=f"seed-other person (n={r['n_seed_person_pairs']})")
        ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_xlabel(xl); ax.set_ylabel("fraction of pairs"); ax.legend(); ax.grid(True, axis="y")
    save(fig, "vast_B0_seed_pair_evidence.png")


def vast_E1_pr():
    r = load(V / "E1" / "results.json")
    runs = [x for x in r["runs"] if x["split"] == "test"]
    grid = r["pr_grid"]
    methods = [m["name"] for m in r["config"]["methods"]]
    fig, ax = plt.subplots(figsize=(COL, 2.8))
    on_axis = []
    for m in methods:
        pr = np.nanmean([x["pr_curve"][m] for x in runs], axis=0)
        if np.nanmax(pr) < 0.02:
            on_axis.append(m)
            continue
        ax.plot(grid, pr, label=m, markevery=2, **style(m))
    if on_axis:
        ax.plot([], [], " ", label="on axis (max precision < 0.02):\n" + ",\n".join(on_axis))
    ax.set_xlabel("recall (retained held-out persons)"); ax.set_ylabel("interpolated precision"); ax.set_ylim(0, 1.02); ax.grid(True)
    ax.legend(loc="upper right", fontsize=5.5)
    save(fig, "vast_E1_pr_test.png")


def vast_E2():
    r = load(V / "E2" / "results.json")
    fr = sorted(r["by_fraction"], key=float); methods = r["config"]["E2"]["methods"]
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    for m in methods:
        ms = [mean_sd([x["metrics"]["primary_person"][m]["AP"] for x in r["by_fraction"][f]["runs"]]) for f in fr]
        ax.errorbar([float(f) for f in fr], [a for a, _ in ms], yerr=[b for _, b in ms], capsize=2, label=m, **style(m))
    ax.set_xlabel("seed fraction of person positives"); ax.set_ylabel("AP (person positives)"); ax.grid(True); ax.legend()
    save(fig, "vast_E2_seed_budget.png")


def vast_E3():
    r = load(V / "E3" / "results.json")
    hs = sorted({c["h_max"] for c in r["cells"]}); ps = sorted({c["prior"] for c in r["cells"]})
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 1.9))
    for ax, key, lab in ((axes[0], "AP_mean", "AP (person positives)"), (axes[1], "frac_unlabelled_above_0.99_mean", "fraction of unlabelled persons > 0.99")):
        M = np.array([[next(c[key] for c in r["cells"] if c["h_max"] == h and c["prior"] == p) for h in hs] for p in ps])
        im = ax.imshow(M, cmap="viridis", vmin=0, vmax=max(1e-9, M.max()) if key == "AP_mean" else 1, aspect="auto")
        ax.set_xticks(range(len(hs))); ax.set_xticklabels(hs); ax.set_yticks(range(len(ps))); ax.set_yticklabels(ps)
        ax.set_xlabel("$h_{max}$"); ax.set_ylabel("prior")
        for i in range(len(ps)):
            for j in range(len(hs)):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=6.5, color="w" if M[i, j] < 0.6 * M.max() else "k")
        fig.colorbar(im, ax=ax, label=lab)
    save(fig, "vast_E3_sweep.png")


def vast_E4():
    r = load(V / "E4" / "results.json")
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    shades = {"0.0": "#08306b", "0.3": "#2171b5", "0.5": "#6baed6", "0.7": "#c6dbef"}
    for d, c in r["curves"].items():
        ax.semilogy(range(1, len(c["residuals"]) + 1), c["residuals"], color=shades.get(d, "k"), label=f"damping {d}")
    ax.set_xlabel("sweep"); ax.set_ylabel("max message change"); ax.grid(True); ax.legend()
    save(fig, "vast_E4_convergence.png")


def vast_E5():
    r = load(V / "E5" / "results.json")
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    for label, cond in r["by_h_max"].items():
        st = SCHEME_STYLE["E1 coupling" if label == "E1" else "toy-scale coupling"]
        s = cond["subgraphs"]
        ax.scatter([x["cycles"] for x in s], [x["max_err"] for x in s], color=st["color"], marker=st["marker"], s=12, label=f"$h_{{max}}$={cond['h_max']}")
    ax.set_xlabel("cycles (edges - nodes + 1)"); ax.set_ylabel("max |LBP - exact|"); ax.set_yscale("symlog", linthresh=1e-8); ax.grid(True); ax.legend()
    save(fig, "vast_E5_error_vs_cycles.png")


def vast_E6():
    r = load(V / "E6" / "results.json")
    lv = sorted(r["by_level"], key=float); methods = r["config"]["E6"]["methods"]
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    for m in methods:
        ms = [mean_sd([x["metrics"]["primary_person"][m]["AP"] for x in r["by_level"][l]["runs"]]) for l in lv]
        ax.errorbar([float(l) for l in lv], [a for a, _ in ms], yerr=[b for _, b in ms], capsize=2, label=m, **style(m))
    ax.set_xlabel("random edges added (fraction of working-graph edges)"); ax.set_ylabel("AP (person positives)"); ax.grid(True); ax.legend(fontsize=5.5)
    save(fig, "vast_E6_noise.png")


def draw_path(nodes, node_labels, edge_labels, colors, fname, width=None):
    import networkx as nx
    G = nx.Graph()
    for (a, b), lab in zip(zip(nodes, nodes[1:]), edge_labels):
        G.add_edge(a, b, label=lab)
    pos = {n: (i, 0) for i, n in enumerate(nodes)}
    fig, ax = plt.subplots(figsize=(width or max(COL, 1.6 * len(nodes)), 1.4))
    nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_color=colors, node_size=650, ax=ax)
    nx.draw_networkx_edges(G, pos, ax=ax, width=1.0)
    for n, (x, y) in pos.items():
        ax.text(x, y - 0.11, node_labels[n], ha="center", va="top", fontsize=6.5)
    nx.draw_networkx_edge_labels(G, pos, nx.get_edge_attributes(G, "label"), font_size=6.5, font_family="serif", ax=ax, bbox=dict(fc="white", ec="none", pad=0.5))
    ax.set_ylim(-0.35, 0.15); ax.axis("off")
    save(fig, fname)


def vast_E7():
    r = load(V / "E7" / "results.json")
    p = r["paths"][0]
    nodes = p["path"]
    labels = {n: f"person {n}\nb={b:.4f}" for n, b in zip(nodes, p["path_beliefs"])}
    edges = [", ".join(f"{c} x{k}" for c, k in s["channels"].items()) + f"\nw={s['weight']:.4f}" for s in p["steps"]]
    colors = ["#2a9d8f"] + ["#8ecae6"] * (len(nodes) - 2) + ["#e76f51"]
    draw_path(nodes, labels, edges, colors, "vast_E7_path.png")


# ---------------------------------------------------------------------------
# Testbed 2 (ICIJ)
# ---------------------------------------------------------------------------

def icij_scan():
    r = load(I / "SCAN" / "results.json")
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.3))
    for scheme in ("reltype", "norm_reltype"):
        rows = r["scan"][scheme]; hs = [x["h_max"] for x in rows]; st = SCHEME_STYLE[scheme]
        axes[0].plot(hs, [x["median"] for x in rows], color=st["color"], marker=st["marker"], label=scheme)
        axes[1].plot(hs, [x["frac_above_0.99"] for x in rows], color=st["color"], marker=st["marker"], label=scheme)
        ch = r["chosen_h_max"][scheme]
        for ax in axes:
            ax.axvline(ch, color=st["color"], ls=":", lw=0.8, label=f"fixed $h_{{max}}$ {scheme} = {ch}")
    axes[1].axhline(r["config"]["SCAN"]["saturation_limit"], color="k", ls="--", lw=0.6, label="saturation limit 0.01")
    for ax, yl in ((axes[0], "median unlabelled belief"), (axes[1], "fraction of unlabelled nodes > 0.99")):
        ax.set_xscale("log"); ax.set_xlabel("$h_{max}$"); ax.set_ylabel(yl); ax.grid(True); ax.legend()
    save(fig, "icij_scan.png")


def icij_E2():
    r = load(I / "E2" / "results.json")
    fr = sorted(r["by_fraction"], key=float); methods = r["config"]["E2"]["methods"]
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    for m in methods:
        ms = [mean_sd([x["metrics"][m]["AP"] for x in r["by_fraction"][f]["runs"]]) for f in fr]
        ax.errorbar([float(f) for f in fr], [a for a, _ in ms], yerr=[b for _, b in ms], capsize=2, label=m, **style(m))
    ax.set_xlabel("seed fraction of sanctioned entities"); ax.set_ylabel("AP (held-out entities)"); ax.grid(True); ax.legend()
    save(fig, "icij_E2_seed_budget.png")


def icij_E5():
    r = load(I / "E5" / "results.json")
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    for name, v in r["by_method"].items():
        s = v["subgraphs"]; st = METHOD_STYLE[name]
        ax.scatter([x["cycles"] for x in s], [x["max_err"] for x in s], color=st["color"], marker=st["marker"], s=12, label=f"{name}, $h_{{max}}$={v['h_max']}")
    ax.set_xlabel("cycles (edges - nodes + 1)"); ax.set_ylabel("max |LBP - exact|"); ax.set_yscale("symlog", linthresh=1e-6); ax.grid(True); ax.legend()
    save(fig, "icij_E5_error_vs_cycles.png")


def icij_E6():
    r = load(I / "E6" / "results.json")
    lv = sorted(r["by_level"], key=float); methods = r["config"]["E6"]["methods"]
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    for m in methods:
        ms = [mean_sd([x["metrics"][m]["AP"] for x in r["by_level"][l]["runs"]]) for l in lv]
        ax.errorbar([float(l) for l in lv], [a for a, _ in ms], yerr=[b for _, b in ms], capsize=2, label=m, **style(m))
    ax.set_xlabel("random edges added (fraction of working-graph edges)"); ax.set_ylabel("AP (held-out entities)"); ax.grid(True); ax.legend()
    save(fig, "icij_E6_noise.png")


def icij_E7():
    """First two-hop path; labels follow the privacy rule via the viewer's display field."""
    r = load(I / "E7" / "results.json")
    viewer = load(I / "E1" / "viewer.json")
    disp = {n["node"]: n["display"] for n in viewer["path_subgraph"]["nodes"]}
    status = {n["node"]: n["status"] for n in viewer["path_subgraph"]["nodes"]}
    p = next((x for x in r["paths"] if x["hops"] >= 2), r["paths"][0])
    nodes = p["path"]
    tag = {"seed": "on list, seed", "held-out positive": "on list, held out", "unlabelled": "not on list"}
    labels = {n: f"{disp[n]}\n({tag[status[n]]})\nb={b:.3f}" for n, b in zip(nodes, p["path_beliefs"])}
    edges = []
    for s in p["steps"]:
        yrs = sorted({d[-4:] for d in s["start_dates"] if d})
        edges.append(", ".join(sorted(set(s["rel_types"]))) + (f" ({'/'.join(yrs)})" if yrs else " (undated)") + f"\nw={s['reltype_weight']:.2f}")
    colors = ["#2a9d8f"] + ["#8ecae6"] * (len(nodes) - 2) + ["#e76f51"]
    draw_path(nodes, labels, edges, colors, "icij_E7_path.png", width=WIDE * 0.75)


def icij_E1_ap():
    """Bar chart of test-draw AP per method (testbed 2 only)."""
    r = load(I / "E1" / "results.json")
    runs = [x for x in r["runs"] if x["split"] == "test"]
    methods = [m["name"] for m in r["config"]["methods"]]
    base = mean_sd([x["metrics"]["base_rate_AP_approx"] for x in runs])[0]
    ms = [mean_sd([x["metrics"][m]["AP"] for x in runs]) for m in methods]
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    x = np.arange(len(methods))
    ax.bar(x, [a for a, _ in ms], yerr=[b for _, b in ms], capsize=2, color=[METHOD_STYLE[m]["color"] for m in methods])
    ax.axhline(base, color="k", ls="--", lw=0.7, label=f"base rate {base:.3f}")
    ax.set_xticks(x); ax.set_xticklabels(methods, rotation=40, ha="right", fontsize=6.5); ax.set_ylabel("AP (held-out entities)"); ax.grid(True, axis="y"); ax.legend()
    save(fig, "icij_E1_ap_test.png")


if __name__ == "__main__":
    for f in (vast_A1, vast_A4, vast_B0, vast_E1_pr, vast_E2, vast_E3, vast_E4, vast_E5, vast_E6, vast_E7,
              icij_scan, icij_E1_ap, icij_E2, icij_E5, icij_E6, icij_E7):
        f()
    print("figures written:")
    for w in written:
        print("  " + w)
