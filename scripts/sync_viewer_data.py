"""Copy the committed viewer exports into viewer/data/ and write an index.

Usage: python scripts/sync_viewer_data.py

Sources (never edited here): results/vast2020/E1/viewer.json and
results/icij/E1/viewer.json. The copies are byte-identical, so the privacy rule
that holds for the sources (CLAUDE.md) holds for the copies. index.json lists
each copy with its testbed, draw, method, row count, candidate-pool sizes
(`n_candidates`, the denominators of the true ranks), whether every row
carries `seed_links` (the Analyst view's "Why it is here" needs it) and `direct_links`
(its centred diagram), how many picks the story subgraph holds, size and sha256;
scripts/validate_viewer.py uses the hash to check the copies are current.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCES = {
    "vast2020": ROOT / "results" / "vast2020" / "E1" / "viewer.json",
    "icij": ROOT / "results" / "icij" / "E1" / "viewer.json",
}
OUT = ROOT / "viewer" / "data"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    for testbed, src in SOURCES.items():
        raw = src.read_bytes()
        d = json.loads(raw)
        dst = OUT / f"{testbed}.json"
        shutil.copyfile(src, dst)
        index.append({
            "id": testbed,
            "file": dst.name,
            "source": str(src.relative_to(ROOT)),
            "testbed": d["testbed"],
            "draw": d["draw"],
            "method": d["method"],
            "n_ranked": len(d["ranked"]),
            "n_candidates": d["n_candidates"],
            "has_seed_links": all("seed_links" in r for r in d["ranked"]),
            "has_direct_links": all("direct_links" in r for r in d["ranked"]),
            "n_story_picks": len(d.get("story_subgraph", {}).get("picks", [])),
            "n_paths": len(d["path_subgraph"]["paths"]),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        })
        print(f"copied {src.relative_to(ROOT)} -> {dst.relative_to(ROOT)} ({len(raw):,} bytes)")
    (OUT / "index.json").write_text(json.dumps({"files": index}, indent=2) + "\n")
    print(f"wrote {(OUT / 'index.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
