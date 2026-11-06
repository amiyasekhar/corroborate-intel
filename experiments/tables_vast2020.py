"""Print plain-text tables from results/vast2020/*/results.json for docs/notes.md.

Usage: python experiments/tables_vast2020.py E1 [dev|test] [--path results/vast2020/E1_raw/results.json] | E2 | E3 | E6

Means and standard deviations are recomputed here from the per-draw metrics
stored in each results.json. The sd is the sample sd (ddof=1); the "summary"
blocks inside older results.json files hold the population sd and are not used.
"""

import json
import pathlib
import sys

import numpy as np

OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "vast2020"
COLS = ["AP", "P@25", "P@50", "P@100", "R@50", "R@100", "R@50_full", "R@100_full"]


DDOF = 1


def stat(runs, setname, m, k):
    """(mean, sample sd) of metric k for method m over a list of per-draw metric dicts."""
    v = np.array([r[setname][m][k] for r in runs], dtype=float)
    return float(np.nanmean(v)), (float(np.nanstd(v, ddof=DDOF)) if len(v) > DDOF else float("nan"))


def ms(runs, setname, m, k):
    a, b = stat(runs, setname, m, k)
    return f"{a:.3f}±{b:.3f}"


def table(runs, setname, methods, cols=COLS):
    """runs: list of per-draw metric dicts (the 'metrics' field of each run)."""
    print(f"      {'method':30}" + "".join(f"{c:>14}" for c in cols))
    for m in methods:
        if m in runs[0][setname] and isinstance(runs[0][setname][m], dict) and "AP" in runs[0][setname][m]:
            print(f"      {m:30}" + "".join(f"{ms(runs, setname, m, c):>14}" for c in cols))


def E1(split="test", path=None):
    r = json.loads((pathlib.Path(path) if path else OUT / "E1" / "results.json").read_text())
    runs = [x for x in r["runs"] if x.get("split", split) == split]
    methods = [m["name"] for m in r["config"]["methods"]] if "methods" in r["config"] else list(runs[0]["metrics"]["primary_person"].keys())
    methods = [m for m in methods if isinstance(runs[0]["metrics"]["primary_person"].get(m), dict)]
    mets = [x["metrics"] for x in runs]
    print(f"E1 {split} draws: {[x.get('draw', x.get('graph', {}).get('draw')) for x in runs]} (sd is sample sd, ddof={DDOF})")
    for mode in (runs[0]["graphs"] if "graphs" in runs[0] else {}):
        g = [x["graphs"][mode] for x in runs]
        print(f"  graph {mode}: nodes {np.mean([a['n_nodes'] for a in g]):.0f}, edges {np.mean([a['n_edges'] for a in g]):.0f} "
              f"({min(a['n_edges'] for a in g)}-{max(a['n_edges'] for a in g)}), held-out persons retained "
              f"{[a['heldout_person_in_graph'] for a in g]} of {g[0]['heldout_person_total']} "
              f"(mean {np.mean([a['heldout_person_retained_fraction'] for a in g]):.3f})")
    for setname in ("primary_person", "secondary_all"):
        print(f"  --- {setname}: candidates {np.mean([m[setname]['n_candidates'] for m in mets]):.0f}, positives in candidates "
              f"{np.mean([m[setname]['n_positives_in_candidates'] for m in mets]):.1f}, full {np.mean([m[setname]['n_positives_full'] for m in mets]):.0f}")
        table(mets, setname, methods)
    print("  per-draw primary AP:")
    for x in runs:
        print(f"    draw {x.get('draw', x.get('graph', {}).get('draw'))}: " + " ".join(f"{m}={x['metrics']['primary_person'][m]['AP']:.3f}" for m in methods))
    print("  LBP: coupling ratio 2h<w-deg>, iterations, converged, median unlabelled belief:")
    for k in (runs[0]["lbp"] if "coupling_ratio_2h_mean_weighted_degree" in next(iter(runs[0]["lbp"].values())) else {}):
        print(f"    {k:30} ratio {np.mean([x['lbp'][k]['coupling_ratio_2h_mean_weighted_degree'] for x in runs]):.4f} "
              f"iters {[x['lbp'][k]['iterations'] for x in runs]} conv {all(x['lbp'][k]['converged'] for x in runs)} "
              f"median unl {np.mean([x['lbp'][k]['median_belief_unlabelled'] for x in runs]):.4f} "
              f"eff. degree {np.mean([x['lbp'][k]['effective_mean_degree'] for x in runs]):.1f} mean w {np.mean([x['lbp'][k]['mean_effective_weight'] for x in runs]):.5f}"
              + (f" pseudo-neg hits {[x['lbp'][k].get('pseudo_negatives_that_are_heldout_positives') for x in runs]}" if "n_pseudo_negatives" in runs[0]["lbp"][k] else ""))


def E2():
    r = json.loads((OUT / "E2" / "results.json").read_text())
    fr = sorted(r["by_fraction"], key=float)
    methods = r["config"]["E2"].get("methods") or [m["name"] for m in r["config"]["methods"]]
    print(f"E2 draws {r['draws']}: AP (primary) by seed fraction (sample sd)")
    print(f"      {'method':30}" + "".join(f"{f:>14}" for f in fr))
    for m in methods:
        print(f"      {m:30}" + "".join(f"{ms([x['metrics'] for x in r['by_fraction'][f]['runs']], 'primary_person', m, 'AP'):>14}" for f in fr))
    print("      retained held-out persons (mean):" + "".join(f"{np.mean([x['graphs']['hop1']['heldout_person_retained_fraction'] for x in r['by_fraction'][f]['runs']]):>14.3f}" for f in fr))
    print("      seeds:" + "".join(f"{r['by_fraction'][f]['runs'][0]['graphs']['hop1']['n_seeds']:>14}" for f in fr))


def E6():
    r = json.loads((OUT / "E6" / "results.json").read_text())
    lv = sorted(r["by_level"], key=float)
    methods = r["config"]["E6"].get("methods") or [m["name"] for m in r["config"]["methods"]]
    print(f"E6: AP (primary) by noise level (fraction of working-graph edges added), draws {r.get('draws_complete_at_all_levels')} (sample sd)")
    print(f"      {'method':30}" + "".join(f"{l:>14}" for l in lv))
    for m in methods:
        if m in r["by_level"][lv[0]]["summary"]["primary_person"]:
            print(f"      {m:30}" + "".join(f"{ms([x['metrics'] for x in r['by_level'][l]['runs']], 'primary_person', m, 'AP'):>14}" for l in lv))
    for k in ("P@25", "R@100_full"):
        print(f"      {'lbp_norm ' + k:30}" + "".join(f"{stat([x['metrics'] for x in r['by_level'][l]['runs']], 'primary_person', 'lbp_norm', k)[0]:>14.3f}" for l in lv))
    print("      edges (mean):" + "".join(f"{np.mean([x['n_edges']['hop1'] for x in r['by_level'][l]['runs']]):>14.0f}" for l in lv))


def E3():
    r = json.loads((OUT / "E3" / "results.json").read_text())
    hs = sorted({c["h_max"] for c in r["cells"]}); ps = sorted({c["prior"] for c in r["cells"]})
    print(f"E3 ({r['scheme']}, draws {r['draws']}): AP mean / converged fraction / median unlabelled belief")
    print(f"      {'prior':8}" + "".join(f"{h:>22}" for h in hs))
    for p in ps:
        row = []
        for h in hs:
            c = next(x for x in r["cells"] if x["h_max"] == h and x["prior"] == p)
            row.append(f"{c['AP_mean']:.3f} / {c['frac_converged']:.1f} / {c['median_belief_unlabelled_mean']:.3f}")
        print(f"      {p:<8}" + "".join(f"{x:>22}" for x in row))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--path"), None)
    name = args[0]
    if name == "E1":
        E1(args[1] if len(args) > 1 else "test", path)
    else:
        {"E2": E2, "E3": E3, "E6": E6}[name]()
