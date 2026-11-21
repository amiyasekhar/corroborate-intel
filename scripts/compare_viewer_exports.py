"""Prove a regenerated viewer export changed nothing but the additive keys.

Usage: python scripts/compare_viewer_exports.py OLD.json NEW.json

Checks that every key of OLD is present in NEW with an identical value (floats
compared exactly, not within a tolerance), with these allowances only:
  - NEW may have extra top-level keys (n_candidates, n_heldout_entities, story_subgraph);
  - each ranked row of NEW may have extra `ranks`, `seed_links` and `direct_links` keys.
Whatever OLD already has is compared: when OLD carries `ranks`, every rank
range must be unchanged too. Prints the number of scores and rank ranges
compared and exits 1 on any difference.
"""

from __future__ import annotations

import json
import sys

ALLOWED_TOP = {"n_candidates", "n_heldout_entities", "story_subgraph"}
ALLOWED_ROW = {"ranks", "seed_links", "direct_links"}


def main() -> int:
    old = json.load(open(sys.argv[1]))
    new = json.load(open(sys.argv[2]))
    diffs: list[str] = []
    extra_top = set(new) - set(old)
    if not extra_top <= ALLOWED_TOP:
        diffs.append(f"unexpected new top-level keys {sorted(extra_top - ALLOWED_TOP)}")
    for k in old:
        if k not in new:
            diffs.append(f"top-level key {k!r} missing from the new file")
        elif k != "ranked" and old[k] != new[k]:
            diffs.append(f"top-level key {k!r} differs")
    if len(old["ranked"]) != len(new["ranked"]):
        diffs.append(f"ranked has {len(old['ranked'])} rows in old, {len(new['ranked'])} in new")
    n_scores = 0
    n_ranks = 0
    for i, (a, b) in enumerate(zip(old["ranked"], new["ranked"])):
        extra = set(b) - set(a)
        if not extra <= ALLOWED_ROW:
            diffs.append(f"ranked[{i}] unexpected new keys {sorted(extra - ALLOWED_ROW)}"); break
        for k in a:
            if k not in b:
                diffs.append(f"ranked[{i}] key {k!r} missing"); break
            if k == "scores":
                if set(a[k]) != set(b[k]):
                    diffs.append(f"ranked[{i}] score keys differ"); break
                for m, v in a[k].items():
                    n_scores += 1
                    if v != b[k][m]:
                        diffs.append(f"ranked[{i}] node {a['node']} score {m}: {v!r} != {b[k][m]!r}")
            elif k == "ranks":
                for m, by_scope in a[k].items():
                    for sc, v in by_scope.items():
                        n_ranks += 1
                        if b[k].get(m, {}).get(sc, "missing") != v:
                            diffs.append(f"ranked[{i}] node {a['node']} rank {m}/{sc}: {v!r} != {b[k].get(m, {}).get(sc)!r}")
            elif a[k] != b[k]:
                diffs.append(f"ranked[{i}] key {k!r} differs: {a[k]!r} != {b[k]!r}")
        if len(diffs) > 20:
            break
    for d in diffs[:20]:
        print("DIFF " + d)
    print(f"compare_viewer_exports: {len(old['ranked'])} rows, {n_scores} scores and {n_ranks} rank ranges compared, {len(diffs)} difference(s)")
    return 1 if diffs else 0


if __name__ == "__main__":
    raise SystemExit(main())
