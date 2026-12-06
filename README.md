# corroborate-intel

My final project for CS 5100 (Northeastern, Fall 2026). The paper is
[docs/report/main.pdf](docs/report/main.pdf). The version it describes is the git tag `cs5100-final`.

The question: you know a few entities of interest in a relationship graph. Which other entities
should you look at next, and which links put them on the list? I rank them with damped loopy belief
propagation (LBP) on a pairwise binary Markov random field, where each edge's coupling is scaled by
how much I trust that link. I compare it against simple baselines and against exact inference on
small subgraphs.

I test it on two graphs, kept fully separate in the code, results and figures:

1. **VAST 2020 Mini-Challenge 1.** A synthetic communication graph with planted groups. Dense:
   people have hundreds of contacts.
2. **ICIJ Offshore Leaks, labelled with OpenSanctions.** Real leaked company records. Sparse: the
   median degree is 1. A sanctions listing is list membership, not proof of anything, and being
   unlisted is not proof of anything either.

Short version of the results: the raw model mostly tracks degree on the dense graph. A
degree-normalised version does about as well as the best one-line baseline there. On the sparse
graph, counting seeds within two hops beats LBP. The details, and why, are in the paper.

A ranked entity is a reason to review some records. It is never a conclusion about that entity.

## Layout

| Path | What is there |
|---|---|
| `src/corroborate/` | The method: MRF construction, LBP, exact inference (brute force and variable elimination), baselines, metrics, evidence paths |
| `src/corroborate/testbeds/` | One loader per dataset |
| `experiments/` | Experiment runners and their configs (`experiments/configs/*.json`) |
| `results/` | Every result as JSON, with the config that produced it written into the file |
| `tests/` | pytest tests. LBP has to match exact inference on trees to 1e-8 |
| `docs/report/` | The paper source, its figures and tables, and the build files |
| `docs/notes.md` | Working notes: what each step built, the equations, and what can go wrong |
| `viewer/` | A small read-only web page for browsing the ranked lists and evidence paths |
| `scripts/` | Data conversion, figure and table generation, and checks |

## Setup

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
python -m pytest -q
```

The tests run without the raw data.

## Rebuilding the figures and tables

All results are committed under `results/`, so the paper's figures and tables can be regenerated
without downloading anything:

```bash
python scripts/make_figures.py
python scripts/make_tables.py
python scripts/check_claims.py
```

`check_claims.py` checks the numbers quoted in `main.tex` against the result files.

To build the PDF you need TeX Live with `latexmk`, or Docker (the Makefile falls back to the image
in `docs/report/Dockerfile`):

```bash
cd docs/report
make image   # only if using Docker, once
make pdf
```

## Rerunning the experiments

This needs the raw data, which is not in the repo because of its size. Put it here:

- **VAST 2020 MC1**: the challenge archive from the
  [VAST Challenge repository](https://visualdata.wustl.edu/varepository/VAST_Challenge_2020/challenges/Mini-Challenge_1/),
  saved as `data/raw/vast/vast2020_mc1.zip`. Then run `python scripts/convert_vast2020.py`. The
  archive has no central directory, so `unzip` refuses it; the script reads it directly.
- **ICIJ Offshore Leaks**: the CSV export from
  [offshoreleaks-data.icij.org](https://offshoreleaks-data.icij.org/offshoreleaks/csv/full-oldb.LATEST.zip),
  unzipped into `data/raw/icij/`.
- **OpenSanctions**: only the entities that link to ICIJ records are used. That extract is already
  committed as `data/processed/icij_linked_entities.jsonl`. It was made with
  `scripts/filter_icij.py` from the [default dataset](https://www.opensanctions.org/datasets/default/)
  snapshot of 2026-11-04.

The labels for VAST come from the official reviewer guide, also committed under `data/processed/`.

Then:

```bash
python experiments/run_vast2020.py E1 E2 E3 E4 E5 E6 E7
python experiments/run_icij.py SCAN TRIV E1 E2 E5 E6 E7
```

Each experiment writes `results/<testbed>/<experiment>/results.json`. Seeds are fixed in the
configs, so a rerun gives the same numbers. `--draws 1` runs a quick smoke test on one draw. The
VAST runs are the slow ones; E7 alone takes about 7.5 minutes on a laptop, while the ICIJ runs take
seconds to minutes.

## The viewer

```bash
cd viewer
python -m http.server 8000
```

Then open http://localhost:8000. It has a plain-language view and a research view with every method
and diagnostic. It reads the exported files in `viewer/data/` and needs no network access.

## Privacy

On the ICIJ testbed, a name is shown only for entities on the OpenSanctions sanctions list, which
are public list records. Everyone else appears as a node type and id, for example
"officer 80000191". This holds for the paper and for the current results, notes, figures and viewer.
`tests/test_icij_privacy.py` checks the evidence paths, the viewer export and the notes.

Two places are not covered:

- `data/processed/icij_linked_entities.jsonl` is an extract of the published OpenSanctions dataset. It keeps
  the names of its own records, including 785 entities that are linked to the list but not on it.
  The loader ignores those records.
- Two early commits (`b041424`, `cbd61fc`) were made before the rule was adopted. Their versions of
  the notes, the E7 results and the viewer export name unlisted nodes on the evidence paths. Commit
  `63ebe1b` replaced those names with node types and ids.
