"""Check the numbers and wording in docs/report/main.tex.

Usage: python scripts/check_claims.py [path/to/main.tex]

1. Numbers. Every number with at least two significant digits in the Abstract,
   Experiments and Conclusion (LaTeX comments, \\input, \\includegraphics,
   \\label and \\caption lines excluded) must match some value in a results JSON
   under results/ (viewer.json excluded) or in a generated table under
   docs/report/tables/, within rounding to the printed precision. A printed
   percentage also matches a stored fraction (54.3\\% <- 0.543).
2. Words, anywhere outside comments: guilty, suspect, suspicious, criminal, spy,
   proves, confirms; "significantly" unless a test name follows; "beats" and
   "outperforms" (also outperform, outperformed; not "beat") unless the same sentence has "within one standard deviation"
   or a per-draw count such as "5 of 7".
3. ICIJ names. Any ICIJ node name in the text that belongs to a node not on the
   sanctions list is flagged (privacy rule, CLAUDE.md). Needs the raw node CSVs
   under data/raw/icij/; without them this check is skipped with a warning.

Exits 1 if anything is flagged, 0 otherwise.
"""

from __future__ import annotations

import bisect
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEX = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "report" / "main.tex"
TABLES = ROOT / "docs" / "report" / "tables"
RESULTS = ROOT / "results"
LABELS = ROOT / "data" / "processed" / "icij_linked_entities.jsonl"
RAW_ICIJ = ROOT / "data" / "raw" / "icij"

NUM_RE = re.compile(r"(?<![\w.\\])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?(?:\s*\\?%)?")
TEST_NAMES = r"(t-test|t test|wilcoxon|sign test|permutation test|bootstrap|mann-whitney|binomial test|paired test)"
SKIP_LINE = re.compile(r"\\(input|includegraphics|label|caption|begin|end|setlength|bibliography|nocite|usepackage|documentclass|section|subsection|title|author|affiliations|pdfinfo|setcounter|def|urlstyle)\b")


def strip_comments(line: str) -> str:
    out, i = [], 0
    while i < len(line):
        c = line[i]
        if c == "\\" and i + 1 < len(line):
            out.append(line[i:i + 2]); i += 2; continue
        if c == "%":
            break
        out.append(c); i += 1
    return "".join(out)


def sections(lines: list[str]) -> dict[str, tuple[int, int]]:
    """Line ranges (0-based, end exclusive) of Abstract, Experiments, Conclusion."""
    def find(pat, start=0):
        for i in range(start, len(lines)):
            if re.search(pat, lines[i]):
                return i
        return None
    out = {}
    a, b = find(r"\\begin\{abstract\}"), find(r"\\end\{abstract\}")
    if a is not None and b is not None:
        out["Abstract"] = (a + 1, b)
    e = find(r"\\section\{Experiments\}")
    c = find(r"\\section\{Conclusion\}")
    end = find(r"\\bibliography\{|\\end\{document\}", c or 0) or len(lines)
    if e is not None:
        out["Experiments"] = (e + 1, c if c is not None else end)
    if c is not None:
        out["Conclusion"] = (c + 1, end)
    return out


def sig_digits(tok: str) -> int:
    t = re.sub(r"[eE][-+]?\d+$", "", tok.replace(",", "").replace("%", "").replace("\\", "").strip().lstrip("+-"))
    digits = t.replace(".", "").lstrip("0")
    return len(digits)


def collect_values() -> list[float]:
    vals: list[float] = []

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            vals.append(float(x))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str):
            for m in NUM_RE.finditer(x):
                try:
                    vals.append(float(m.group(0).replace(",", "").replace("\\%", "").replace("%", "").strip()))
                except ValueError:
                    pass

    for p in RESULTS.rglob("*.json"):
        if p.name == "viewer.json":
            continue
        walk(json.loads(p.read_text()))
    for p in TABLES.glob("*.tex"):
        txt = "\n".join(strip_comments(l) for l in p.read_text().splitlines())
        for m in NUM_RE.finditer(txt):
            try:
                vals.append(float(m.group(0).replace(",", "").replace("{,}", "").replace("\\%", "").replace("%", "").strip()))
            except ValueError:
                pass
    vals = sorted(set(vals) | {abs(v) for v in vals})
    return vals


def matches(tok: str, vals: list[float]) -> bool:
    is_pct = "%" in tok
    clean = tok.replace(",", "").replace("\\%", "").replace("%", "").strip()
    try:
        x = float(clean)
    except ValueError:
        return True
    dec = len(clean.split(".")[1].split("e")[0].split("E")[0]) if "." in clean else 0
    if "e" in clean.lower():
        mant = clean.lower().split("e")[0]
        mdec = len(mant.split(".")[1]) if "." in mant else 0
        tol = 0.5 * 10 ** (int(clean.lower().split("e")[1]) - mdec) * 1.0001
    else:
        tol = 0.5 * 10 ** (-dec) * 1.0001
    targets = [(x, tol), (abs(x), tol)]
    if is_pct:
        targets += [(x / 100.0, tol / 100.0), (abs(x) / 100.0, tol / 100.0)]
    for t, tl in targets:
        i = bisect.bisect_left(vals, t - tl)
        if i < len(vals) and vals[i] <= t + tl:
            return True
    return False


def unlisted_names() -> tuple[set[str] | None, str]:
    if not (RAW_ICIJ / "nodes-officers.csv").exists():
        return None, "raw ICIJ node CSVs not found under data/raw/icij; ICIJ name check skipped"
    import pandas as pd
    listed_ids = set()
    listed_names = set()
    for line in LABELS.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "sanction" in (r.get("topics") or []) and r.get("schema") in ("Person", "Company", "Organization", "LegalEntity"):
            listed_names.add(norm(r.get("name") or ""))
            for ref in r.get("icij_refs", []):
                m = re.match(r"^icijol-(\d+)$", ref)
                if m:
                    listed_ids.add(int(m.group(1)))
    names = set()
    frames = [pd.read_csv(RAW_ICIJ / f, usecols=["node_id", "name"], dtype={"node_id": "int64", "name": "string"})
              for f in ("nodes-entities.csv", "nodes-officers.csv", "nodes-intermediaries.csv", "nodes-others.csv")]
    for df in frames:
        listed_names.update(norm(nm) for nm in df.loc[df["node_id"].isin(listed_ids) & df["name"].notna(), "name"])
    for df in frames:
        df = df[~df["node_id"].isin(listed_ids) & df["name"].notna()]
        for nm in df["name"]:
            n = norm(nm)
            if len(n) >= 8 and len(n.split()) >= 2 and n not in listed_names:
                names.add(n)
    return names, ""


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(s).lower())).strip()


SCI_TEX = re.compile(r"(\d+(?:\.\d+)?)\s*(?:\\times|\\cdot)\s*10\^\{?(-?\d+)\}?")
POW10 = re.compile(r"(?<![\d.])10\^\{?(-?\d+)\}?")


def latex_numbers(text: str) -> str:
    """Rewrite 8.9 \\times 10^{-9} as 8.9e-9 and a bare 10^{-8} as 1e-8 so they are read as one number."""
    text = SCI_TEX.sub(lambda m: f"{m.group(1)}e{m.group(2)}", text)
    return POW10.sub(lambda m: f"1e{m.group(1)}", text)


def main() -> int:
    lines = TEX.read_text().splitlines()
    flags = []
    body = [latex_numbers(strip_comments(l)) for l in lines]

    # 1. numbers
    vals = collect_values()
    for name, (a, b) in sections(lines).items():
        for i in range(a, b):
            text = body[i]
            if not text.strip() or SKIP_LINE.search(text):
                continue
            for m in NUM_RE.finditer(text):
                tok = m.group(0)
                if sig_digits(tok) < 2:
                    continue
                if not matches(tok, vals):
                    flags.append(f"line {i + 1} [{name}] number {tok.strip()} not found in results/*.json or tables/*.tex at printed precision")

    # 2. words
    full = [(i + 1, t) for i, t in enumerate(body) if t.strip()]
    for i, t in full:
        for w in (r"\bguilty\b", r"\bsuspect(s|ed)?\b", r"\bsuspicious\b", r"\bcriminals?\b", r"\bspy\b", r"\bspies\b", r"\bproves?\b", r"\bconfirms?\b"):
            for m in re.finditer(w, t, re.I):
                flags.append(f"line {i} word '{m.group(0)}'")
        for m in re.finditer(r"\bsignificantly\b", t, re.I):
            if not re.search(TEST_NAMES, t[m.end():m.end() + 80], re.I):
                flags.append(f"line {i} word 'significantly' without a test name after it")
    # sentences across lines, with the line each sentence starts on
    joined, starts = "", []
    for i, t in full:
        starts.append((len(joined), i)); joined += t.strip() + " "
    pos = 0
    for s_ in re.split(r"(?<=[.!?])\s+", joined):
        k = joined.find(s_, pos); pos = k + len(s_)
        line = max((ln for off, ln in starts if off <= k), default="?")
        if re.search(r"\b(beats|outperforms?|outperformed)\b", s_, re.I):
            if not (re.search(r"within one standard deviation", s_, re.I) or re.search(r"\b\d+ of \d+\b|\ball \d+\b", s_)):
                flags.append(f"line {line} 'beats'/'outperforms' without 'within one standard deviation' or a per-draw count in the sentence: {s_.strip()[:100]}")

    # 3. ICIJ names of unlisted nodes
    names, warn = unlisted_names()
    if names is None:
        print("WARNING: " + warn)
    else:
        mt = next((i + 1 for i, l in enumerate(lines) if "\\maketitle" in l), 0)
        for i, t in full:
            if i <= mt:
                continue  # title, author and affiliation block are not body text
            # candidate names are runs of capitalised (or all-caps / numeric) tokens, as names are written
            raw = re.findall(r"[\w.()&'-]+", t)
            run: list[str] = []
            runs = []
            for w in raw + ["."]:
                if w[:1].isupper() or w[:1].isdigit():
                    run.append(w)
                else:
                    if len(run) >= 2:
                        runs.append(run)
                    run = []
            for r_ in runs:
                toks = norm(" ".join(r_)).split()
                for n in range(2, 9):
                    for k in range(len(toks) - n + 1):
                        g = " ".join(toks[k:k + n])
                        if g in names:
                            flags.append(f"line {i} names ICIJ node not on the sanctions list: '{g}'")

    for f in flags:
        print("FLAG " + f)
    print(f"check_claims: {TEX.relative_to(ROOT) if TEX.is_relative_to(ROOT) else TEX}: {len(flags)} flag(s)")
    return 1 if flags else 0


if __name__ == "__main__":
    sys.exit(main())
