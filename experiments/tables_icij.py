"""Plain-text tables from results/icij/*/results.json for docs/notes.md section 5.

Usage: python experiments/tables_icij.py E1 [dev|test] [--suffix _addr] | E2 | E5 | E7 | TRIV | SCAN
Means and sample sd (ddof=1) are recomputed from per-draw metrics.
"""

import json
import pathlib
import sys

import numpy as np

OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "icij"
COLS = ["AP", "P@25", "P@50", "P@100", "R@50", "R@100", "R@50_reachable", "R@100_reachable", "R@50_full", "R@100_full"]


def stat(mets, m, k):
    v = np.array([x[m][k] for x in mets], dtype=float)
    return float(np.nanmean(v)), (float(np.nanstd(v, ddof=1)) if len(v) > 1 else float("nan"))


def ms(mets, m, k):
    a, b = stat(mets, m, k)
    return f"{a:.3f}±{b:.3f}"


def E1(split="test", suffix=""):
    r = json.loads((OUT / f"E1{suffix}" / "results.json").read_text())
    runs = [x for x in r["runs"] if x["split"] == split]
    mets = [x["metrics"] for x in runs]
    methods = [m["name"] for m in r["config"]["methods"] if m["name"] in mets[0]]
    print(f"E1{suffix} {split} draws {[x['draw'] for x in runs]} (address_edges={r['config'].get('address_edges')}; sample sd)")
    g = [x["graph"] for x in runs]
    print(f"  working graph: nodes {np.mean([a['n_nodes'] for a in g]):.0f} ({min(a['n_nodes'] for a in g)}-{max(a['n_nodes'] for a in g)}), edges {np.mean([a['n_edges'] for a in g]):.0f} "
          f"({min(a['n_edges'] for a in g)}-{max(a['n_edges'] for a in g)}), degree mean {np.mean([a['degree_mean'] for a in g]):.2f} median {np.mean([a['degree_median'] for a in g]):.1f}, capped {any(a['capped'] for a in g)}")
    print(f"  held-out entities {mets[0]['n_heldout_full']}; reachable (2 hops, hub rule) {[a['reachable_2hop_with_hub_rule'] for a in g]}; ignoring hub rule {[a['reachable_2hop_ignoring_hub_rule'] for a in g]}; retained {[a['retained_in_working_graph'] for a in g]}")
    print(f"  candidates {np.mean([m['n_candidates'] for m in mets]):.0f}; base-rate AP (retained / candidates) {np.mean([m['base_rate_AP_approx'] for m in mets]):.4f}")
    print(f"      {'method':20}" + "".join(f"{c:>16}" for c in COLS))
    for m in methods:
        print(f"      {m:20}" + "".join(f"{ms(mets, m, c):>16}" for c in COLS))
    print("  per-draw AP:")
    for x in runs:
        print(f"    draw {x['draw']}: " + " ".join(f"{m}={x['metrics'][m]['AP']:.3f}" for m in methods))
    if "lbp" in runs[0]:
        print("  LBP: coupling ratio, sweeps, converged, median unlabelled belief, frac>0.99:")
        for k in runs[0]["lbp"]:
            print(f"    {k:14} ratio {np.mean([x['lbp'][k]['coupling_ratio_2h_mean_weighted_degree'] for x in runs]):.3f} sweeps {[x['lbp'][k]['iterations'] for x in runs]} "
                  f"conv {all(x['lbp'][k]['converged'] for x in runs)} median {np.mean([x['lbp'][k]['median_belief_unlabelled'] for x in runs]):.4f} "
                  f">0.99 {np.mean([x['lbp'][k]['frac_unlabelled_above_0.99'] for x in runs]):.4f}")


def E2():
    r = json.loads((OUT / "E2" / "results.json").read_text())
    fr = sorted(r["by_fraction"], key=float); names = r["config"]["E2"]["methods"]
    print(f"E2 draws {r['config']['E2']['draws']}: AP by seed fraction (sample sd)")
    print(f"      {'method':20}" + "".join(f"{f:>16}" for f in fr))
    for m in names:
        print(f"      {m:20}" + "".join(f"{ms([x['metrics'] for x in r['by_fraction'][f]['runs']], m, 'AP'):>16}" for f in fr))
    for key in ("n_heldout_full", "n_heldout_reachable", "n_heldout_in_graph", "n_candidates"):
        print(f"      {key:20}" + "".join(f"{np.mean([x['metrics'][key] for x in r['by_fraction'][f]['runs']]):>16.1f}" for f in fr))
    print(f"      {'graph nodes':20}" + "".join(f"{np.mean([x['graph']['n_nodes'] for x in r['by_fraction'][f]['runs']]):>16.0f}" for f in fr))


def E5():
    r = json.loads((OUT / "E5" / "results.json").read_text())
    print("E5:", "refused", r["refused_width_over_max"], "attempts", r["attempts"])
    for name, v in r["by_method"].items():
        s = v["summary"]; sub = v["subgraphs"]
        print(f"  {name} h_max={v['h_max']}: max_err mean {s['max_err_mean']:.4g} max {s['max_err_max']:.4g}, mean_err mean {s['mean_err_mean']:.4g}; corr(cycles) {s['corr_max_err_cycles']}, corr(width) {s['corr_max_err_width']}; "
              f"cycles {s['cycles_range']} width {s['width_range']}; converged {s['frac_converged']}; sweeps max {max(x['lbp_iterations'] for x in sub)}; VE-BF max diff {max(x['ve_bf_max_diff'] for x in sub):.1e}; t_ve {min(x['t_ve'] for x in sub):.3f}-{max(x['t_ve'] for x in sub):.3f}s t_bf {min(x['t_bf'] for x in sub):.3f}-{max(x['t_bf'] for x in sub):.3f}s")
        print("    per subgraph (n, edges, cycles, width, seeds, max_err):", [(x["n"], x["edges"], x["cycles"], x["induced_width"], x["n_seeds"], round(x["max_err"], 4)) for x in sub])


def E7():
    r = json.loads((OUT / "E7" / "results.json").read_text())
    print(f"E7 method {r['method']} draw {r['draw']}")
    for p in r["paths"]:
        print(f"  belief {p['belief']:.4f} hops {p['hops']} seed-neighbours {p['n_seed_neighbours']} two-moderate {p['two_moderate_links_not_one_strong']}: {p['sentence']}")
        for s in p["steps"]:
            print(f"      {s['from']} - {s['to']}: w_norm {s['weight']:.4f} w_reltype {s['reltype_weight']:.2f} records {s['records']} {sorted(set(s['rel_types']))} links {sorted(set(x for x in s['links'] if x))} dates {sorted(set(x for x in s['start_dates'] if x))}")


def E6():
    r = json.loads((OUT / "E6" / "results.json").read_text())
    lv = sorted(r["by_level"], key=float); names = r["config"]["E6"]["methods"]
    print(f"E6 draws {r['by_level'][lv[0]]['draws']}: AP by noise level (sample sd)")
    print(f"      {'method':20}" + "".join(f"{l:>16}" for l in lv))
    for m in names:
        print(f"      {m:20}" + "".join(f"{ms([x['metrics'] for x in r['by_level'][l]['runs']], m, 'AP'):>16}" for l in lv))
    print(f"      {'edges (mean)':20}" + "".join(f"{np.mean([x['n_edges'] for x in r['by_level'][l]['runs']]):>16.0f}" for l in lv))
    for k in ("lbp_reltype",):
        print(f"      {k + ' ratio':20}" + "".join(f"{np.mean([x['lbp'][k]['coupling_ratio_2h_mean_weighted_degree'] for x in r['by_level'][l]['runs']]):>16.3f}" for l in lv))
        print(f"      {k + ' frac>0.99':20}" + "".join(f"{np.mean([x['lbp'][k]['frac_unlabelled_above_0.99'] for x in r['by_level'][l]['runs']]):>16.3f}" for l in lv))


def TRIV():
    r = json.loads((OUT / "TRIV" / "results.json").read_text())
    for x in r["runs"]:
        m = x["metrics"]
        print(f"  draw {x['draw']}: base rate {m['base_rate_AP_approx']:.4f} two_hop_count {m['two_hop_count']['AP']:.3f} degree {m['degree']['AP']:.3f} max_direct_edge {m['max_direct_edge']['AP']:.3f}")


def SCAN():
    r = json.loads((OUT / "SCAN" / "results.json").read_text())
    for scheme, rows in r["scan"].items():
        print(f"  {scheme} (chosen h_max {r['chosen_h_max'][scheme]})")
        for x in rows:
            print(f"    h={x['h_max']:<5} median {x['median']:.4f} max {x['max']:.4f} >0.99 {x['frac_above_0.99']:.4f} rho(deg) {x['spearman_degree']:.2f} sweeps {x['sweeps']} ratio {x['coupling_ratio']:.3f}")
    print("  corroboration:", json.dumps(r["corroboration"], indent=1)[:3000])


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    suffix = next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--suffix"), "")
    name = args[0]
    if name == "E1":
        E1(args[1] if len(args) > 1 else "test", suffix)
    else:
        {"E2": E2, "E5": E5, "E6": E6, "E7": E7, "TRIV": TRIV, "SCAN": SCAN}[name]()
