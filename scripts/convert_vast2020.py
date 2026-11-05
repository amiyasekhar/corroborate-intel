"""Convert the VAST 2020 MC1 archive to column files under data/interim/vast2020/.

Usage:
    python scripts/convert_vast2020.py [ZIP] [OUT_DIR]

Defaults: ZIP = data/raw/vast/vast2020_mc1.zip, OUT_DIR = data/interim/vast2020.
The archive has no central directory; see corroborate.testbeds.mc1zip.
"""

import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from corroborate.testbeds.mc1zip import convert_graph_entry

ZIP = sys.argv[1] if len(sys.argv) > 1 else "data/raw/vast/vast2020_mc1.zip"
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/interim/vast2020"

t0 = time.time()
last = [0]


def progress(r):
    if r.blocks - last[0] >= 10:
        last[0] = r.blocks
        print(f"  block {r.blocks}: {r.rows:,} rows kept, {r.dropped:,} dropped, {time.time() - t0:.0f}s", flush=True)


res = convert_graph_entry(ZIP, OUT, progress=progress)
print(f"done in {time.time() - t0:.0f}s: {res.rows:,} rows, {res.dropped:,} dropped, {res.blocks} blocks")
print(f"skipped {len(res.skipped_entries)} other entries")
if res.dropped_samples:
    print("dropped samples:")
    for s in res.dropped_samples:
        print("  ", s)
