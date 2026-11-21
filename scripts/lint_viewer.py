"""Language lint for the viewer (CLAUDE.md language rule).

Usage: python scripts/lint_viewer.py

Fails if any banned word appears, as a whole word in any letter case, in the
viewer's source or content: every .html, .css, .js, .json and .md file under
viewer/, except viewer/vendor/ (third-party code), viewer/data/ (copies of the
exports, checked by validate_viewer.py; an entity name there is data, not our
wording) and viewer/screenshots/.

Exits 1 if anything is found, 0 otherwise.
"""

from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
VIEWER = ROOT / "viewer"
SKIP_DIRS = {"vendor", "data", "screenshots"}
EXTENSIONS = {".html", ".css", ".js", ".json", ".md"}
BANNED = ["guilty", "suspect", "suspects", "suspected", "suspicious", "criminal", "criminals", "flagged", "spy", "spies"]
PATTERN = re.compile(r"\b(" + "|".join(BANNED) + r")\b", re.IGNORECASE)


def main() -> int:
    hits = []
    n = 0
    for p in sorted(VIEWER.rglob("*")):
        if not p.is_file() or p.suffix not in EXTENSIONS:
            continue
        if SKIP_DIRS & set(p.relative_to(VIEWER).parts[:-1]):
            continue
        n += 1
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            for m in PATTERN.finditer(line):
                hits.append(f"{p.relative_to(ROOT)}:{i}: banned word '{m.group(0)}'")
    for h in hits:
        print("FAIL " + h)
    print(f"lint_viewer: {n} file(s) checked, {len(hits)} hit(s)")
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main())
